"""
Session-level feature extraction for the Security Risk Scoring Framework.

Input : raw EVENT-level audit log (CSV/DataFrame) with at least
            timestamp, user_id, event_type  (LOGIN_FAILED | LOGIN_SUCCESS | TRANSACTION | ADMIN_ACTION | LOGOUT)
        and optionally
            session_id, ip_address, ip_country, registered_country, amount
        (if `session_id` is missing the log is sessionized with a 30-minute inactivity gap;
         if `registered_country` is missing the user's most frequent ip_country is used.)
Output: one row per session with the 10 behavioural features from section 6 of the proposal.

Design rules
  * No look-ahead: every "vs. the user's own baseline" feature uses ONLY that user's earlier sessions.
  * Ground-truth columns (scenario / is_malicious), when present, are carried through for evaluation
    but are never used to build a feature.
  * When a user has too little history for a baseline, the feature takes a neutral value
    (z-score 0, ratios 1.0) rather than a guess.

Usage:
    python features.py --events outputs/audit_logs.csv --out outputs/session_features.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

FEATURES = [
    "failed_login_count",        # failed logins in a sliding window ending at the session's last event
    "login_hour",                # hour of the session's first event (0-23)
    "transaction_amount_zscore",  # largest txn in session vs. user's history, z-score on log(1+amount)
    "transaction_frequency",     # session txn/hour relative to the user's own baseline (1.0 = typical)
    "admin_action_count",        # privileged/administrative actions in the session
    "unique_ip_count",           # distinct IPs used within the session
    "session_duration",          # session minutes relative to the user's own average (1.0 = typical)
    "days_since_last_login",     # days since the user's previous successful login
    "weekend_flag",              # 1 if the session starts on Sat/Sun
    "ip_country_mismatch",       # 1 if any event came from a country other than the registered one
]
LABEL_COLS = ["scenario", "is_malicious"]
REQUIRED = ["timestamp", "user_id", "event_type"]


def sessionize(events: pd.DataFrame, gap_minutes: int = 30) -> pd.Series:
    """Fallback sessionization: a new session starts after `gap_minutes` of user inactivity."""
    e = events.sort_values(["user_id", "timestamp"])
    gap = e.groupby("user_id")["timestamp"].diff() > pd.Timedelta(minutes=gap_minutes)
    n = gap.groupby(e["user_id"]).cumsum()
    return (e["user_id"].astype(str) + "-" + n.astype(int).astype(str)).reindex(events.index)


def _prior_cum(df: pd.DataFrame, col: str, by: str = "user_id") -> pd.Series:
    """Sum of `col` over the user's EARLIER sessions (df must be sorted by user, start)."""
    return df.groupby(by)[col].cumsum() - df[col]


def build_session_features(events: pd.DataFrame, users: pd.DataFrame | None = None, window_minutes: int = 30,
                           min_history_sessions: int = 3, min_history_txns: int = 5,
                           dur_floor_min: float = 5.0) -> pd.DataFrame:
    ev = events.copy()
    missing = [c for c in REQUIRED if c not in ev.columns]
    if missing:
        raise ValueError(f"audit log is missing required columns: {missing}")
    ev["timestamp"] = pd.to_datetime(ev["timestamp"])
    if "session_id" not in ev.columns:
        ev["session_id"] = sessionize(ev)
    for c in ("ip_address", "ip_country", "amount"):
        if c not in ev.columns:
            ev[c] = np.nan if c == "amount" else None

    # registered country
    if users is not None and "registered_country" in users.columns:
        ev = ev.drop(columns=["registered_country"], errors="ignore").merge(
            users[["user_id", "registered_country"]], on="user_id", how="left")
    elif "registered_country" not in ev.columns:
        mode = ev.dropna(subset=["ip_country"]).groupby("user_id")["ip_country"].agg(lambda s: s.mode().iloc[0])
        ev["registered_country"] = ev["user_id"].map(mode)

    et = ev["event_type"].str.upper()
    ev["is_fail"] = (et == "LOGIN_FAILED").astype(int)
    ev["is_succ"] = (et == "LOGIN_SUCCESS").astype(int)
    ev["is_txn"] = (et == "TRANSACTION").astype(int)
    ev["is_admin"] = (et == "ADMIN_ACTION").astype(int)
    ev["geo_mismatch"] = (ev["ip_country"].notna() & ev["registered_country"].notna()
                          & (ev["ip_country"] != ev["registered_country"])).astype(int)
    ev["log_amt"] = np.where(ev["is_txn"] == 1, np.log1p(ev["amount"].astype(float).clip(lower=0)), np.nan)
    ev["succ_ts"] = ev["timestamp"].where(ev["is_succ"] == 1)

    # ------------------------------------------------------------------ one row per session
    s = ev.groupby("session_id").agg(
        user_id=("user_id", "first"), start=("timestamp", "min"), end=("timestamp", "max"),
        n_events=("event_type", "size"), n_fail_in_session=("is_fail", "sum"), n_txn=("is_txn", "sum"),
        admin_action_count=("is_admin", "sum"), unique_ip_count=("ip_address", "nunique"),
        ip_country_mismatch=("geo_mismatch", "max"), max_log_amt=("log_amt", "max"),
        sum_log_amt=("log_amt", "sum"), succ_ts=("succ_ts", "min"),
    ).reset_index()
    for c in LABEL_COLS:
        if c in ev.columns:
            s[c] = ev.groupby("session_id")[c].agg("max" if c == "is_malicious" else "first").reindex(s["session_id"]).values
    s = s.sort_values(["user_id", "start", "session_id"]).reset_index(drop=True)

    s["duration_min"] = (s["end"] - s["start"]).dt.total_seconds() / 60.0
    s["login_hour"] = s["start"].dt.hour
    s["weekend_flag"] = (s["start"].dt.dayofweek >= 5).astype(int)

    # ------------------------------------------------------------------ failed logins in a sliding window
    fails = ev.loc[ev["is_fail"] == 1].groupby("user_id")["timestamp"].apply(lambda x: np.sort(x.values))
    out = np.zeros(len(s), dtype=int)
    win = np.timedelta64(window_minutes, "m")
    for uid, idx in s.groupby("user_id").indices.items():
        f = fails.get(uid)
        if f is None:
            continue
        starts, ends = s["start"].values[idx], s["end"].values[idx]
        out[idx] = np.searchsorted(f, ends, side="right") - np.searchsorted(f, starts - win, side="left")
    s["failed_login_count"] = out

    # ------------------------------------------------------------------ amount z-score vs user's earlier txns
    s["sq_log_amt"] = ev.loc[ev["is_txn"] == 1].assign(q=lambda d: d["log_amt"] ** 2).groupby("session_id")["q"].sum() \
        .reindex(s["session_id"]).fillna(0).values
    s["sum_log_amt"] = s["sum_log_amt"].fillna(0)
    p_n, p_sum, p_sq = _prior_cum(s, "n_txn"), _prior_cum(s, "sum_log_amt"), _prior_cum(s, "sq_log_amt")
    mean = p_sum / p_n.replace(0, np.nan)
    std = np.sqrt(((p_sq / p_n.replace(0, np.nan)) - mean ** 2).clip(lower=0)).clip(lower=0.15)
    z = (s["max_log_amt"] - mean) / std
    s["transaction_amount_zscore"] = z.where((p_n >= min_history_txns) & (s["n_txn"] > 0), 0.0).clip(-10, 10).fillna(0.0)

    # ------------------------------------------------------------------ txn frequency vs user's baseline rate
    rate = s["n_txn"] / (s["duration_min"].clip(lower=dur_floor_min) / 60.0)
    has_txn = (s["n_txn"] > 0).astype(int)
    s["_rate_w"] = rate.where(has_txn == 1, 0.0)
    s["_has_txn"] = has_txn
    p_rate_sum, p_rate_cnt = _prior_cum(s, "_rate_w"), _prior_cum(s, "_has_txn")
    base = (p_rate_sum / p_rate_cnt.replace(0, np.nan)).clip(lower=0.5)
    freq = (rate / base).where(p_rate_cnt >= min_history_sessions, 1.0).where(has_txn == 1, 0.0)
    s["transaction_frequency"] = freq.clip(upper=50).fillna(1.0)

    # ------------------------------------------------------------------ session duration vs user's average
    s["_one"] = 1
    p_dur_sum, p_cnt = _prior_cum(s.assign(_d=s["duration_min"]), "_d"), _prior_cum(s, "_one")
    avg = (p_dur_sum / p_cnt.replace(0, np.nan)).clip(lower=1.0)
    s["session_duration"] = (s["duration_min"] / avg).where(p_cnt >= min_history_sessions, 1.0).clip(upper=50).fillna(1.0)

    # ------------------------------------------------------------------ days since previous successful login
    prev_succ = s.groupby("user_id")["succ_ts"].transform(lambda x: x.shift(1).ffill())
    s["days_since_last_login"] = (s["start"] - prev_succ).dt.total_seconds() / 86400.0   # NaN for a user's first login

    cols = ["session_id", "user_id", "start"] + FEATURES + ["n_events"] + [c for c in LABEL_COLS if c in s.columns]
    return s[cols].rename(columns={"start": "session_start"}).sort_values("session_start").reset_index(drop=True)


def model_matrix(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Feature matrix ready for scikit-learn. NaN (e.g. first-ever login) -> 0; all-NaN columns are dropped."""
    feats = features or [f for f in FEATURES if f in df.columns and df[f].notna().any()]
    return df[feats].astype(float).fillna(0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="outputs/audit_logs.csv")
    ap.add_argument("--users", default=None, help="optional users.csv with registered_country")
    ap.add_argument("--out", default="outputs/session_features.csv")
    a = ap.parse_args()
    ev = pd.read_csv(a.events)
    users = pd.read_csv(a.users) if a.users else None
    feats = build_session_features(ev, users)
    feats.to_csv(a.out, index=False)
    print(feats.shape, "->", a.out)
    print(feats[FEATURES].describe().T[["mean", "50%", "max"]].round(2).to_string())
