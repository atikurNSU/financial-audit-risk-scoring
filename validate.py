"""
End-to-end validation: generate -> extract features -> train the 4 proposal models -> hybrid 0-100 score.

    python validate.py                       # synthetic audit logs only
    python validate.py --ieee ../data/ieee-fraud-detection   # + IEEE-CIS (needs the Kaggle files)

Splits are TIME-ORDERED (first 80% train, last 20% test) so the model never sees the future.
Writes outputs/validation_report.md
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import FEATURES, build_session_features, model_matrix
from risk_score import AnomalyScaler, band, hybrid_score
from synthetic_audit_logs import generate

SEED = 42


def models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=2,
                                                class_weight="balanced_subsample", random_state=SEED),
    }


def metrics(y, score, thr):
    pred = (score >= thr).astype(int)
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred), F1=f1_score(y, pred), ROC_AUC=roc_auc_score(y, score),
                PR_AUC=average_precision_score(y, score))


def run(X, y, label, with_hybrid=True, rf_iso_sample=200_000):
    """X sorted by time. Returns (results DataFrame, fitted RF, hybrid scores on test, y_test)."""
    cut = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    print(f"\n### {label}: train={len(Xtr):,} test={len(Xte):,}  fraud/malicious rate train={ytr.mean():.2%} test={yte.mean():.2%}")
    rows, fitted = {}, {}
    for name, m in models().items():
        t = time.time()
        m.fit(Xtr, ytr)
        rows[name] = metrics(yte, m.predict_proba(Xte)[:, 1], 0.5)
        fitted[name] = m
        print(f"  {name:20s} {time.time() - t:5.1f}s")
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=2).fit(Xtr.sample(min(len(Xtr), rf_iso_sample), random_state=SEED))
    scaler = AnomalyScaler(iso, Xtr)
    a_te = scaler(Xte)
    rows["Isolation Forest"] = metrics(yte, a_te, 100 * (1 - ytr.mean()))     # alert on the top-prevalence% most anomalous
    res = pd.DataFrame(rows).T
    hy = None
    if with_hybrid:
        hy = hybrid_score(fitted["Random Forest"].predict_proba(Xte)[:, 1], a_te, alpha=0.7)
        res.loc["Hybrid (0.7 RF + 0.3 IF) @ score>=61"] = metrics(yte, hy, 61)
    return res, fitted["Random Forest"], hy, yte


def md(df):
    return df.round(3).to_markdown() if hasattr(df, "to_markdown") else df.round(3).to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ieee", default=None)
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--days", type=int, default=120)
    a = ap.parse_args()
    out = ["# Validation report (auto-generated)\n"]

    # ---------------- synthetic audit logs at three difficulty levels
    sweep = {}
    for diff in (0.0, 0.35, 0.7):
        ev, users = generate(a.users, a.days, 0.06, diff, SEED)
        f = build_session_features(ev, users)
        X, y = model_matrix(f), f["is_malicious"].astype(int)
        res, rf, hy, yte = run(X, y, f"synthetic audit logs (difficulty={diff})")
        sweep[diff] = res
        if diff == 0.35:
            main_res, main_rf, main_hy, main_y, main_f = res, rf, hy, yte, f
            imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
            cut = int(len(f) * 0.8)
            te = f.iloc[cut:].assign(score=hy)
            te["band"] = band(te["score"]).values
            bands = te.groupby("band").agg(sessions=("score", "size"), malicious=("is_malicious", "sum"),
                                           malicious_rate=("is_malicious", "mean")).reindex(["Low", "Medium", "High", "Critical"])
            per_sc = te[te.is_malicious == 1].groupby("scenario").agg(sessions=("score", "size"),
                                                                       mean_score=("score", "mean"),
                                                                       share_flagged_high_or_critical=("score", lambda s: (s >= 61).mean()))
            benign = te[(te.is_malicious == 0) & (te.scenario != "normal")].groupby("scenario").agg(
                sessions=("score", "size"), mean_score=("score", "mean"), share_flagged_high_or_critical=("score", lambda s: (s >= 61).mean()))
            normal = te[te.scenario == "normal"]["score"]

    out += ["## 1. Synthetic audit logs (time-ordered 80/20 split, difficulty = 0.35)\n", md(main_res), "\n",
            "### Random Forest feature importance\n", md(imp.to_frame("importance")), "\n",
            "### Risk bands on the test set (hybrid score)\n", md(bands), "\n",
            "### Mean hybrid score by attack scenario\n", md(per_sc), "\n",
            "### Legitimate-but-unusual sessions (hard negatives) - should score LOW\n", md(benign),
            f"\n`normal` sessions: mean score {normal.mean():.1f}, share >= 61: {(normal >= 61).mean():.2%}\n",
            "## 2. Robustness to attack stealth (Random Forest / Hybrid)\n"]
    rows = {f"difficulty={d}": {"RF F1": r.loc["Random Forest", "F1"], "RF PR_AUC": r.loc["Random Forest", "PR_AUC"],
                                 "RF ROC_AUC": r.loc["Random Forest", "ROC_AUC"], "IF ROC_AUC": r.loc["Isolation Forest", "ROC_AUC"],
                                 "Hybrid F1": r.iloc[-1]["F1"]} for d, r in sweep.items()}
    out += [md(pd.DataFrame(rows).T), "\n"]

    # ---------------- IEEE-CIS
    if a.ieee:
        from ieee_pipeline import available_features, build_ieee_features
        d = build_ieee_features(a.ieee)
        base = available_features(d)
        y = d["isFraud"]
        res1, rf1, _, _ = run(d[base].fillna(0.0), y, f"IEEE-CIS proposal features ({len(base)})", with_hybrid=False)
        cols = base + [c for c in ["TransactionAmt", "ProductCD_code", "has_device_info", "n_email_domains_card", "dist1", "D1", "D3", "D10", "C1", "C13"]]
        res2, rf2, _, _ = run(d[cols].fillna(-1.0), y, "IEEE-CIS proposal features + raw Vesta columns", with_hybrid=False)
        out += ["## 3. IEEE-CIS (time-ordered 80/20; labels are real fraud flags)\n",
                f"Features available: {base}\n", "### Proposal-style features only\n", md(res1), "\n",
                "### + TransactionAmt / ProductCD / D1,D3,D10 / C1,C13 / device flag\n", md(res2), "\n"]
        print(md(res1)); print(md(res2))

    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/validation_report.md").write_text("\n".join(out))
    print("\n" + "\n".join(out[:12]))


if __name__ == "__main__":
    main()
