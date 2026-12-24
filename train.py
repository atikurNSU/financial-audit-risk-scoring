"""
Train the production model used by the dashboard.

  1. load (or generate) synthetic audit logs  ->  session features
  2. time-ordered 80/20 split
  3. Random Forest tuned with 5-fold GridSearchCV (scoring = F1, as in the proposal)
  4. Isolation Forest (unsupervised, labels unused) + percentile scaler
  5. save everything to models/risk_model.joblib and test metrics to models/metrics.json

    python train.py                        # uses outputs/audit_logs.csv if present, else generates it
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import FEATURES, build_session_features, model_matrix
from risk_score import AnomalyScaler, band, hybrid_score
from synthetic_audit_logs import generate
from validate import metrics

SEED = 42
GRID_RF = {"n_estimators": [100, 200], "max_depth": [8, 12, 16], "min_samples_leaf": [2, 5]}


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.nanargmax(f1))])


def main():
    Path("models").mkdir(exist_ok=True)
    p = Path("outputs/audit_logs.csv")
    if p.exists():
        ev, users = pd.read_csv(p), pd.read_csv("outputs/users.csv")
    else:
        ev, users = generate(600, 120, 0.06, 0.35, SEED)
    f = build_session_features(ev, users)
    X, y = model_matrix(f, FEATURES), f["is_malicious"].astype(int)
    cut = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    print(f"train={len(Xtr):,} test={len(Xte):,}  malicious rate train={ytr.mean():.2%} test={yte.mean():.2%}")

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # --- Random Forest ---
    t = time.time()
    gs = GridSearchCV(RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1), GRID_RF,
                      scoring="f1", cv=skf, n_jobs=2, refit=True)
    gs.fit(Xtr, ytr)
    rf = gs.best_estimator_
    rf_oof = cross_val_predict(clone(rf), Xtr, ytr, cv=skf, method="predict_proba", n_jobs=2)[:, 1]
    thr_rf = best_f1_threshold(ytr, rf_oof)
    print(f"RF done in {time.time() - t:.0f}s  best={gs.best_params_}  cv_f1={gs.best_score_:.3f}")

    # --- Logistic Regression ---
    lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    lr_pipe.fit(Xtr, ytr)
    lr_oof = cross_val_predict(clone(lr_pipe), Xtr, ytr, cv=skf, method="predict_proba", n_jobs=2)[:, 1]
    thr_lr = best_f1_threshold(ytr, lr_oof)
    print(f"LR done  thr={thr_lr:.2f}")

    # --- Decision Tree ---
    dt = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, max_depth=8, min_samples_leaf=20)
    dt.fit(Xtr, ytr)
    dt_oof = cross_val_predict(clone(dt), Xtr, ytr, cv=skf, method="predict_proba", n_jobs=2)[:, 1]
    thr_dt = best_f1_threshold(ytr, dt_oof)
    print(f"DT done  thr={thr_dt:.2f}")

    # --- Gradient Boosting ---
    gb = HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced", max_iter=200, max_depth=6, learning_rate=0.1)
    gb.fit(Xtr, ytr)
    gb_oof = cross_val_predict(clone(gb), Xtr, ytr, cv=skf, method="predict_proba", n_jobs=2)[:, 1]
    thr_gb = best_f1_threshold(ytr, gb_oof)
    print(f"GB done  thr={thr_gb:.2f}")

    # --- Isolation Forest ---
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=2).fit(Xtr)
    scaler = AnomalyScaler(iso, Xtr)
    thr_if = 100.0 * (1.0 - ytr.mean())

    p_te, a_te = rf.predict_proba(Xte)[:, 1], scaler(Xte)
    hy = hybrid_score(p_te, a_te, 0.7)
    m = {"random_forest": metrics(yte, p_te, 0.5), "isolation_forest": metrics(yte, a_te, 100 * (1 - ytr.mean())),
         "hybrid_alpha_0.7_threshold_61": metrics(yte, hy, 61)}
    m["best_params"], m["cv_f1"] = gs.best_params_, gs.best_score_
    m["band_counts_test"] = band(hy).value_counts().to_dict()
    ref = Xtr.describe().T[["mean", "50%", "std"]].round(3).to_dict("index")

    all_thresholds = {"Logistic Regression": thr_lr, "Decision Tree": thr_dt,
                      "Random Forest": thr_rf, "Gradient Boosting": thr_gb,
                      "Isolation Forest": thr_if}

    joblib.dump({"rf": rf, "lr": lr_pipe, "dt": dt, "gb": gb,
                 "scaler": scaler, "features": FEATURES, "alpha": 0.7, "reference": ref,
                 "thresholds": all_thresholds}, "models/risk_model.joblib")
    Path("models/metrics.json").write_text(json.dumps(m, indent=2, default=float))
    print(json.dumps({k: v for k, v in m.items() if k != "band_counts_test"}, indent=2, default=float))


if __name__ == "__main__":
    main()
