"""
IEEE-CIS Fraud Detection  ->  proposal feature schema.

IEEE-CIS is a *transaction* dataset, not an audit log, so only part of the proposal's 10-feature
vector can be reproduced. This module builds every feature that has an honest counterpart and leaves the
rest as NaN (reported in `AVAILABILITY`) so nothing is silently invented.

"User"  : `card1` (the card identifier - the usual proxy for a customer in this competition)
"Time"  : `TransactionDT` is seconds from an UNKNOWN reference date -> hour-of-day is usable
          (commonly assumed), but weekend_flag is only a proxy (day 0 may not be a Monday).
All per-user baselines are expanding (earlier transactions only) -> no look-ahead.

Feature            IEEE source / definition                                          Status
failed_login_count -                                                                 unavailable
login_hour         hour of TransactionDT                                             direct
txn_amount_zscore  log1p(TransactionAmt) vs the card's EARLIER transactions          direct
txn_frequency      txns in the current hour / card's earlier avg per active hour     direct
admin_action_count -                                                                 unavailable
unique_ip_count    -  (no IP address in this dataset)                                unavailable
session_duration   -                                                                 unavailable
days_since_last_login  days since the card's previous transaction                    proxy
weekend_flag       (TransactionDT // 86400) % 7 in {5, 6}                            proxy
ip_country_mismatch addr1/addr2 differs from the card's most common addr1/addr2      proxy (billing geography)

Usage:
    python ieee_pipeline.py --dir /path/to/ieee-fraud-detection --out outputs/ieee_features.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES

AVAILABILITY = {
    "failed_login_count": "unavailable", "login_hour": "direct", "transaction_amount_zscore": "direct",
    "transaction_frequency": "direct", "admin_action_count": "unavailable", "unique_ip_count": "unavailable",
    "session_duration": "unavailable", "days_since_last_login": "proxy (days since previous txn)",
    "weekend_flag": "proxy (reference day unknown)", "ip_country_mismatch": "proxy (addr1/addr2 vs card mode)",
}
# Extra, human-readable IEEE columns that are useful for the model and for SHAP (kept separate from the 10).
EXTRA = ["TransactionAmt", "ProductCD_code", "has_device_info", "n_email_domains_card", "dist1", "D1", "D3", "D10", "C1", "C13"]


def build_ieee_features(data_dir: str | Path, nrows: int | None = None) -> pd.DataFrame:
    d = Path(data_dir)
    cols = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "addr1", "addr2",
            "dist1", "P_emaildomain", "D1", "D3", "D10", "C1", "C13"]
    t = pd.read_csv(d / "train_transaction.csv", usecols=cols, nrows=nrows)
    ident = pd.read_csv(d / "train_identity.csv", usecols=["TransactionID", "DeviceType"])
    t = t.merge(ident, on="TransactionID", how="left").sort_values("TransactionDT", kind="stable").reset_index(drop=True)

    g = t.groupby("card1")
    n_prior = g.cumcount()                                       # earlier txns on this card
    la = np.log1p(t["TransactionAmt"].clip(lower=0))
    cs = la.groupby(t["card1"]).cumsum() - la
    cs2 = (la ** 2).groupby(t["card1"]).cumsum() - la ** 2
    mean = cs / n_prior.replace(0, np.nan)
    std = np.sqrt(((cs2 / n_prior.replace(0, np.nan)) - mean ** 2).clip(lower=0)).clip(lower=0.15)
    t["transaction_amount_zscore"] = ((la - mean) / std).where(n_prior >= 5, 0.0).clip(-10, 10).fillna(0.0)

    hour_bucket = t["TransactionDT"] // 3600
    in_hour = t.groupby(["card1", hour_bucket]).cumcount() + 1   # txns on this card in the current hour so far
    new_bucket = (in_hour == 1).astype(int)
    prior_active_hours = new_bucket.groupby(t["card1"]).cumsum() - new_bucket
    base = (n_prior / prior_active_hours.replace(0, np.nan)).clip(lower=1.0)
    t["transaction_frequency"] = (in_hour / base).where(n_prior >= 3, 1.0).clip(upper=50).fillna(1.0)

    t["login_hour"] = (t["TransactionDT"] // 3600) % 24
    t["weekend_flag"] = (((t["TransactionDT"] // 86400) % 7).isin([5, 6])).astype(int)
    t["days_since_last_login"] = g["TransactionDT"].diff() / 86400.0

    def _mode(s):
        s = s.dropna()
        return s.mode().iloc[0] if len(s) else np.nan
    m1, m2 = g["addr1"].transform(_mode), g["addr2"].transform(_mode)
    t["ip_country_mismatch"] = (((t["addr1"].notna() & (t["addr1"] != m1)) |
                                 (t["addr2"].notna() & (t["addr2"] != m2)))).astype(int)

    for f in ("failed_login_count", "admin_action_count", "unique_ip_count", "session_duration"):
        t[f] = np.nan                                            # no honest counterpart in this dataset
    t["ProductCD_code"] = t["ProductCD"].astype("category").cat.codes
    t["has_device_info"] = t["DeviceType"].notna().astype(int)
    t["n_email_domains_card"] = g["P_emaildomain"].transform("nunique")

    keep = ["TransactionID", "card1", "TransactionDT", "isFraud"] + FEATURES + EXTRA
    return t[keep]


def available_features(df: pd.DataFrame, include_extra: bool = False) -> list[str]:
    feats = [f for f in FEATURES if df[f].notna().any()]
    return feats + ([e for e in EXTRA if e in df.columns] if include_extra else [])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../data/ieee-fraud-detection")
    ap.add_argument("--out", default="outputs/ieee_features.csv")
    ap.add_argument("--nrows", type=int, default=None)
    a = ap.parse_args()
    df = build_ieee_features(a.dir, a.nrows)
    df.to_csv(a.out, index=False)
    print(df.shape, "->", a.out)
    for k, v in AVAILABILITY.items():
        print(f"  {k:28s} {v}")
