"""
SHAP explanations for the risk model.

SHAP values of a scikit-learn Random Forest are expressed in PROBABILITY units, so
    contribution (risk points) = shap_value * 100
and  base_value*100 + sum(contributions) = the supervised part of the score (Random Forest probability * 100).
(The Isolation Forest part of the hybrid score is not explained by SHAP; the dashboard says so.)

    python explain.py          # writes outputs/shap_global.png from a sample of session features
"""
from __future__ import annotations

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from features import FEATURES  # noqa: E402

LABELS = {
    "failed_login_count": "Failed logins",
    "login_hour": "Login hour",
    "transaction_amount_zscore": "Unusual transaction amount",
    "transaction_frequency": "Transaction speed vs. normal",
    "admin_action_count": "Admin actions",
    "unique_ip_count": "Different IP addresses",
    "session_duration": "Session length vs. normal",
    "days_since_last_login": "Days since last login",
    "weekend_flag": "Weekend activity",
    "ip_country_mismatch": "Login from unexpected country",
}


def label(feature: str) -> str:
    """Human-readable name for a feature."""
    if feature.startswith("V") and feature[1:].isdigit():
        return f"{feature} (anonymised PCA component)"
    return LABELS.get(feature, feature)


def describe(feature: str, v: float) -> str:
    """Plain-English reading of a feature value for an analyst."""
    if feature == "failed_login_count":
        return f"{int(v)} failed login(s) in the 30-minute window"
    if feature == "login_hour":
        return f"session started at {int(v):02d}:00" + (" (off-hours)" if v < 6 or v >= 22 else "")
    if feature == "transaction_amount_zscore":
        return f"largest transaction is {v:.1f} std. deviations from this user's normal"
    if feature == "transaction_frequency":
        return f"transactions {v:.1f}x faster than this user's normal rate"
    if feature == "admin_action_count":
        return f"{int(v)} administrative action(s)"
    if feature == "unique_ip_count":
        return f"{int(v)} different IP address(es) used"
    if feature == "session_duration":
        return f"session {v:.1f}x the user's usual length"
    if feature == "days_since_last_login":
        return f"{v:.1f} days since the previous successful login"
    if feature == "weekend_flag":
        return "activity on a weekend" if v >= 0.5 else "weekday activity"
    if feature == "ip_country_mismatch":
        return "IP country differs from the registered country" if v >= 0.5 else "IP country matches the registered country"
    return f"{feature} = {v:g}"


def load_bundle(path: str = "models/risk_model.joblib") -> dict:
    return joblib.load(path)


def make_explainer(rf) -> shap.TreeExplainer:
    return shap.TreeExplainer(rf)


def shap_matrix(explainer: shap.TreeExplainer, X: pd.DataFrame) -> np.ndarray:
    """(n_samples, n_features) SHAP values for the 'malicious' class, in probability units."""
    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):          # older SHAP: one array per class
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def base_value(explainer: shap.TreeExplainer) -> float:
    ev = np.atleast_1d(explainer.expected_value)
    return float(ev[1] if len(ev) > 1 else ev[0])


def top_factors(shap_row: np.ndarray, x_row: pd.Series, k: int = 3) -> list[dict]:
    """The k features that push the risk score UP the most (falls back to largest |effect| if none do)."""
    order = np.argsort(-shap_row)
    picks = [i for i in order if shap_row[i] > 0.005][:k] or list(np.argsort(-np.abs(shap_row))[:k])
    return [{"feature": x_row.index[i], "label": LABELS.get(x_row.index[i], x_row.index[i]),
             "value": float(x_row.iloc[i]), "points": float(shap_row[i] * 100),
             "reason": describe(x_row.index[i], float(x_row.iloc[i]))} for i in picks]


def global_bar(sv: np.ndarray, columns, path: str) -> None:
    imp = pd.Series(np.abs(sv).mean(axis=0) * 100, index=columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
    ax.barh([LABELS.get(c, c) for c in imp.index], imp.values, color="#2a6f97")
    ax.set_xlabel("Average impact on the risk score (points, 0-100 scale)")
    ax.set_title("What drives the risk score overall (mean |SHAP|)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    from features import build_session_features, model_matrix

    b = load_bundle()
    ev, users = pd.read_csv("outputs/audit_logs.csv"), pd.read_csv("outputs/users.csv")
    f = build_session_features(ev, users)
    X = model_matrix(f, b["features"]).iloc[int(len(f) * 0.8):]
    X = X.sample(min(2000, len(X)), random_state=0)
    ex = make_explainer(b["rf"])
    sv = shap_matrix(ex, X)
    global_bar(sv, X.columns, "outputs/shap_global.png")
    print("wrote outputs/shap_global.png")
