"""
Streamlit dashboard - Security Risk Scoring Framework for Financial Audit Systems

    streamlit run app.py

Two input modes, detected automatically from the uploaded CSV:
  * audit log   (timestamp, user_id, event_type, ...)  ->  10 behavioural features per session  ->  audit-log model
  * credit card (Time, V1..V28, Amount, [Class])       ->  per-transaction scoring               ->  credit-card model
Either way: 0-100 risk score + band, colour-coded table sorted by risk, SHAP top-3 risk factors per row.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from explain import base_value, label, load_bundle, make_explainer, shap_matrix, top_factors  # noqa: E402
from features import FEATURES, REQUIRED, build_session_features, model_matrix  # noqa: E402
from risk_score import BAND_ACTION, band, hybrid_score  # noqa: E402

st.set_page_config(page_title="Audit Log Risk Scoring", page_icon="🛡️", layout="wide")

BAND_STYLE = {"Critical": ("#b3261e", "#ffffff"), "High": ("#e8710a", "#111111"),
              "Medium": ("#f2c94c", "#111111"), "Low": ("#1e8449", "#ffffff")}
BAND_ORDER = ["Critical", "High", "Medium", "Low"]
V_COLS = [f"V{i}" for i in range(1, 29)]
MODEL_FILE = {"audit": "risk_model.joblib", "card": "creditcard_model.joblib"}
EVAL_FILE = {"audit": "synthetic", "card": "creditcard"}


# --------------------------------------------------------------------------- cached helpers
@st.cache_resource(show_spinner=False)
def get_model(profile: str):
    bundle = load_bundle(str(HERE / "models" / MODEL_FILE[profile]))
    return bundle, make_explainer(bundle["rf"])


@st.cache_data(show_spinner="Preparing features...")
def extract(raw: pd.DataFrame, users: pd.DataFrame | None, profile: str, features: tuple) -> tuple[pd.DataFrame, str]:
    if profile == "card":                                          # one row per transaction, no session logic
        f = pd.DataFrame({"session_id": [f"txn-{i + 1}" for i in range(len(raw))], "user_id": "-", "session_start": pd.NaT},
                         index=raw.index)
        for c in features:
            f[c] = raw[c] if c in raw.columns else (raw["Time"] // 3600) % 24 if (c == "hour" and "Time" in raw.columns) else 0.0
        f["Time"] = raw["Time"] if "Time" in raw.columns else np.nan
        if "Class" in raw.columns:
            f["is_malicious"] = raw["Class"].astype(int)
        return f.reset_index(drop=True), "credit-card transactions"
    if all(c in raw.columns for c in FEATURES):                    # already a session-feature table
        f = raw.copy()
        if "session_id" not in f.columns:
            f["session_id"] = [f"row-{i}" for i in range(len(f))]
        if "user_id" not in f.columns:
            f["user_id"] = "n/a"
        if "session_start" not in f.columns:
            f["session_start"] = pd.NaT
        return f, "precomputed features"
    return build_session_features(raw, users), "sessions extracted from events"


@st.cache_data(show_spinner="Explaining top rows with SHAP...")
def explain_rows(X: pd.DataFrame, profile: str) -> tuple[np.ndarray, float]:
    _, ex = get_model(profile)
    return shap_matrix(ex, X), base_value(ex)


def detect_profile(raw: pd.DataFrame) -> str:
    return "card" if all(c in raw.columns for c in V_COLS + ["Amount"]) else "audit"


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Input")
    up = st.file_uploader("CSV file", type="csv", help="An audit log (timestamp, user_id, event_type, ...) "
                          "or a Credit Card file (Time, V1-V28, Amount). The format is detected automatically.")
    up_users = st.file_uploader("Users CSV (optional, audit logs)", type="csv", help="user_id, registered_country")
    c1, c2 = st.columns(2)
    if c1.button("Audit-log demo", width="stretch"):
        st.session_state["demo"] = "audit"
    if c2.button("Credit Card demo", width="stretch"):
        st.session_state["demo"] = "card"
    st.header("Scoring")
    alpha = st.slider("Weight of supervised model (alpha)", 0.0, 1.0, 0.70, 0.05,
                      help="RiskScore = alpha x supervised + (1 - alpha) x anomaly")
    top_n = st.slider("Rows to show", 25, 1000, 200, 25)
    bands_sel = st.multiselect("Risk bands", BAND_ORDER, default=BAND_ORDER)
    st.header("Risk bands")
    st.markdown("\n".join(f"- **{b}** ({r}): {BAND_ACTION[b]}" for b, r in
                          zip(["Low", "Medium", "High", "Critical"], ["0-30", "31-60", "61-85", "86-100"])))

if up is not None:
    st.session_state["demo"] = None

st.title("Audit Log Risk Scoring")
st.caption("Scores each user session (or card transaction) from 0 (normal) to 100 (critical) and shows why.")

# --------------------------------------------------------------------------- load data
raw = users = None
source = ""
try:
    if up is not None:
        raw, source = pd.read_csv(up), up.name
        users = pd.read_csv(up_users) if up_users is not None else None
    elif st.session_state.get("demo") == "audit":
        raw, source = pd.read_csv(HERE / "demo" / "sample_audit_log_labeled.csv"), "audit-log demo (synthetic)"
        users = pd.read_csv(HERE / "demo" / "sample_users.csv")
    elif st.session_state.get("demo") == "card":
        raw, source = pd.read_csv(HERE / "demo" / "creditcard_sample.csv"), "Credit Card demo (3,000 test-period rows, fraud-enriched)"
except Exception as e:  # unreadable file
    st.error(f"Could not read the file: {e}")
    st.stop()

if raw is None:
    st.info("Upload a CSV in the sidebar, or press **Audit-log demo** / **Credit Card demo**.")
    with st.expander("Expected formats", expanded=True):
        st.markdown(
            "**Audit log** - one row per event. Required: `timestamp`, `user_id`, `event_type` "
            "(`LOGIN_FAILED`, `LOGIN_SUCCESS`, `TRANSACTION`, `ADMIN_ACTION`, `LOGOUT`). "
            "Optional: `session_id`, `ip_address`, `ip_country`, `registered_country`, `amount`. "
            "A table that already contains the 10 feature columns is scored directly.  \n"
            "**Credit Card** - the Kaggle layout: `Time`, `V1`...`V28`, `Amount` and optionally `Class` (shown as the actual label).")
        st.code("timestamp,user_id,session_id,event_type,ip_address,ip_country,registered_country,amount\n"
                "2025-03-01 09:12:03,U00042,S0001,LOGIN_SUCCESS,81.22.4.7,US,US,\n"
                "2025-03-01 09:15:40,U00042,S0001,TRANSACTION,81.22.4.7,US,US,54.20", language="csv")
    st.stop()

profile = detect_profile(raw)
if profile == "audit" and not all(c in raw.columns for c in FEATURES):
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        st.error(f"The file is not an audit log or a Credit Card file. Audit logs need column(s): {', '.join(missing)}. "
                 f"Found: {', '.join(raw.columns[:12])}{'...' if len(raw.columns) > 12 else ''}")
        st.stop()
try:
    bundle, _ = get_model(profile)
except FileNotFoundError:
    st.error(f"Model file models/{MODEL_FILE[profile]} is missing. Run `python train.py` (audit) or "
             "`python evaluate.py --datasets creditcard` (Credit Card) first.")
    st.stop()
try:
    feats, how = extract(raw, users, profile, tuple(bundle["features"]))
except Exception as e:
    st.error(f"Could not prepare the data: {e}")
    st.stop()
if feats.empty:
    st.error("No rows found in this file.")
    st.stop()

with st.sidebar:
    ev_path = HERE / "outputs" / "eval" / f"{EVAL_FILE[profile]}.json"
    if ev_path.exists():
        rf_res = json.loads(ev_path.read_text())["models"]["Random Forest"]["tuned"]
        st.caption(f"Model trained on the {'synthetic audit logs' if profile == 'audit' else 'Credit Card data'}. Held-out test: "
                   f"Random Forest F1 {rf_res['F1']:.2f}, ROC-AUC {rf_res['ROC_AUC']:.2f}."
                   + (" Controlled-scenario results, not real-world accuracy." if profile == "audit" else
                      " The test period has only 74 frauds, so the metrics are noisy."))

# --------------------------------------------------------------------------- score
unit = "Transaction" if profile == "card" else "Session"
X0 = model_matrix(feats, bundle["features"])
feats = feats.assign(p_supervised=bundle["rf"].predict_proba(X0)[:, 1], a_anomaly=bundle["scaler"](X0))
feats["risk_score"] = np.round(hybrid_score(feats["p_supervised"], feats["a_anomaly"], alpha), 1)
feats["band"] = band(feats["risk_score"]).values

# ----- Majority Voting (5 models) -----
thresholds = bundle.get("thresholds", {})
vote_count = np.zeros(len(feats), dtype=int)
vote_models = []
# RF vote
if thresholds.get("Random Forest") is not None:
    vote_count += (feats["p_supervised"].values >= thresholds["Random Forest"]).astype(int)
    vote_models.append("RF")
# IF vote
if thresholds.get("Isolation Forest") is not None:
    vote_count += (feats["a_anomaly"].values >= thresholds["Isolation Forest"]).astype(int)
    vote_models.append("IF")
# LR vote
if "lr" in bundle and thresholds.get("Logistic Regression") is not None:
    p_lr = bundle["lr"].predict_proba(X0)[:, 1]
    vote_count += (p_lr >= thresholds["Logistic Regression"]).astype(int)
    vote_models.append("LR")
# DT vote
if "dt" in bundle and thresholds.get("Decision Tree") is not None:
    p_dt = bundle["dt"].predict_proba(X0)[:, 1]
    vote_count += (p_dt >= thresholds["Decision Tree"]).astype(int)
    vote_models.append("DT")
# GB vote
if "gb" in bundle and thresholds.get("Gradient Boosting") is not None:
    p_gb = bundle["gb"].predict_proba(X0)[:, 1]
    vote_count += (p_gb >= thresholds["Gradient Boosting"]).astype(int)
    vote_models.append("GB")

n_voters = len(vote_models)
majority = (n_voters // 2) + 1 if n_voters > 0 else 3
feats["votes"] = vote_count
feats["n_voters"] = n_voters
feats["vote_label"] = [f"{v}/{n_voters}" for v in vote_count]
feats["vote_decision"] = np.where(vote_count >= majority, "Fraud", "Real")

feats = feats.sort_values("risk_score", ascending=False, kind="stable").reset_index(drop=True)
X = model_matrix(feats, bundle["features"])          # rebuilt AFTER sorting so row i of X is row i of feats

counts = feats["band"].value_counts()
st.subheader(f"{len(feats):,} {unit.lower()}s scored  ·  {source}  ·  {how}")
cols = st.columns(5)
cols[0].metric(f"{unit}s", f"{len(feats):,}")
for c, b in zip(cols[1:], BAND_ORDER):
    c.metric(b, f"{int(counts.get(b, 0)):,}", f"{counts.get(b, 0) / len(feats):.1%} of {unit.lower()}s", delta_color="off")

# SHAP for the top rows (shown in the table) -------------------------------------------------
n_explain = min(100, len(feats))
sv_top, base = explain_rows(X.iloc[:n_explain], profile)
reasons = []
for i in range(len(feats)):
    if i < n_explain:
        tf = top_factors(sv_top[i], X.iloc[i], 1)[0]
        reasons.append(f"{tf['label']}: {tf['reason']}")
    else:
        reasons.append("")
feats["main_reason"] = reasons

# --------------------------------------------------------------------------- table
view = feats[feats["band"].isin(bands_sel)].head(top_n)
table = pd.DataFrame({"Rank": view.index + 1, unit: view["session_id"]})
if profile == "audit":
    table["User"] = view["user_id"]
    table["Start"] = pd.to_datetime(view["session_start"]).dt.strftime("%Y-%m-%d %H:%M")
else:
    table["Amount"] = view["Amount"]
    table["Time (s)"] = view["Time"]
table["Risk score"] = view["risk_score"]
table["Band"] = view["band"]
if n_voters > 0:
    table["Votes"] = view["vote_label"]
    table["Decision"] = view["vote_decision"]
table["Main reason (top-100 only)"] = view["main_reason"]
if "is_malicious" in view.columns:
    table["Actual (demo only)"] = np.where(view["is_malicious"] == 1, "malicious" if profile == "audit" else "fraud", "normal")


def style_band(v):
    bg, fg = BAND_STYLE[v]
    return f"background-color: {bg}; color: {fg}; font-weight: 600"


st.markdown(f"#### {unit}s sorted by risk (showing {len(view):,})")
st.dataframe(table.style.map(style_band, subset=["Band"]), hide_index=True, width="stretch", height=360,
             column_config={"Risk score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f"),
                            "Main reason (top-100 only)": st.column_config.TextColumn("Main reason (top-100 only)", width="large")})
st.download_button("Download all scored rows (CSV)",
                   feats.drop(columns=["main_reason", "p_supervised", "a_anomaly", "n_voters"], errors="ignore").to_csv(index=False).encode(),
                   "scored_rows.csv", "text/csv")

# --------------------------------------------------------------------------- detail + SHAP
st.markdown(f"#### Why was a {unit.lower()} scored this way?")
if view.empty:
    st.warning("Nothing in the selected risk bands.")
    st.stop()
labels = [f"#{i + 1}  {r.session_id}  ·  {r.user_id + '  ·  ' if profile == 'audit' else ''}{r.risk_score:.0f} ({r.band})"
          for i, r in view.iterrows()]
choice = st.selectbox(unit, labels, index=0)
idx = int(view.index[labels.index(choice)])
row = feats.loc[idx]

sv_row = sv_top[idx] if idx < n_explain else shap_matrix(get_model(profile)[1], X.iloc[[idx]])[0]
facts = top_factors(sv_row, X.iloc[idx], 3)

left, right = st.columns([1, 1.4])
with left:
    bg, fg = BAND_STYLE[row["band"]]
    st.markdown(f"<div style='background:{bg};color:{fg};padding:14px 18px;border-radius:8px'>"
                f"<div style='font-size:13px;opacity:.9'>Risk score</div>"
                f"<div style='font-size:40px;font-weight:700;line-height:1.1'>{row['risk_score']:.0f}<span style='font-size:18px'> / 100</span></div>"
                f"<div style='font-size:15px;font-weight:600'>{row['band']} risk · {BAND_ACTION[row['band']]}</div></div>",
                unsafe_allow_html=True)
    st.markdown("**Top risk factors**")
    for k, f_ in enumerate(facts, 1):
        st.markdown(f"{k}. **{f_['label']}** - {f_['reason']}  \n&nbsp;&nbsp;&nbsp;&nbsp;pushes the score {f_['points']:+.0f} points")
    st.caption("Explanation covers the supervised (Random Forest) part of the score. "
               "The anomaly (Isolation Forest) part is shown below.")
    st.caption(f"Supervised part: {row['p_supervised'] * 100:.0f}/100  ·  Anomaly part: {row['a_anomaly']:.0f}/100  ·  alpha = {alpha:.2f}")
    if n_voters > 0:
        st.markdown(f"**Majority Voting:** {row['vote_label']} models say fraud → **{row['vote_decision']}**")
    if profile == "card":
        st.caption("Credit Card features V1-V28 are anonymised, so analysts cannot read what they mean. This is why the "
                   "audit-log model, with readable behavioural features, is the main model of the framework.")
with right:
    fig, ax = plt.subplots(figsize=(6.2, 2.6), dpi=140)
    pts = [f_["points"] for f_ in facts][::-1]
    ax.barh([f_["label"] for f_ in facts][::-1], pts, color=["#b3261e" if v > 0 else "#2a6f97" for v in pts])
    ax.axvline(0, color="#888", lw=.8)
    for y_, v in enumerate(pts):
        ax.text(v + (1 if v >= 0 else -1), y_, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=9, color="#888")
    ax.set_xlabel("SHAP contribution to the score (points)", color="#888")
    ax.tick_params(colors="#888")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888")
    ax.set_xlim(min(0, min(pts)) - 6, max(pts) * 1.18 + 4)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with st.expander(f"All {len(bundle['features'])} features for this {unit.lower()}"):
    ref = bundle.get("reference", {})
    full = pd.DataFrame({"Feature": [label(f) for f in bundle["features"]], "Value": [X.iloc[idx][f] for f in bundle["features"]],
                         "Typical (training median)": [ref.get(f, {}).get("50%", np.nan) for f in bundle["features"]],
                         "Effect on score (points)": [sv_row[list(X.columns).index(f)] * 100 for f in bundle["features"]]})
    st.dataframe(full.round(2), hide_index=True, width="stretch")
if profile == "audit" and "event_type" in raw.columns and "session_id" in raw.columns:
    with st.expander("Raw events of this session"):
        st.dataframe(raw[raw["session_id"] == row["session_id"]].sort_values("timestamp"), hide_index=True, width="stretch")
shap_img = HERE / "figures" / f"{EVAL_FILE[profile]}_shap.png"
if not shap_img.exists():
    shap_img = HERE / "outputs" / "shap_global.png"
if shap_img.exists():
    with st.expander("What drives the score overall (SHAP, test period)"):
        st.image(str(shap_img))
