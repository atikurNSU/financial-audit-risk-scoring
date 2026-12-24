"""
Full evaluation (proposal section 8) on three labelled data sources.

  synthetic  : the project's own audit logs (10 session features)
  ieee       : IEEE-CIS Fraud Detection (6 proposal features that exist there + raw Vesta columns)
  creditcard : Kaggle Credit Card Fraud (V1-V28, Amount, hour)

For every source
  * time-ordered split: first 80% of rows train, last 20% test (nothing from the future is seen)
  * 5-fold GridSearchCV (scoring = F1) for Logistic Regression, Decision Tree, Random Forest;
    Isolation Forest is tuned the same way but scored by ROC-AUC (it never sees labels when fitted)
  * operating threshold = the F1-optimal threshold of OUT-OF-FOLD predictions on the tuning rows
    (also reported at the default 0.5); Isolation Forest alerts on the top-(train prevalence)% most anomalous
  * hybrid risk score = 0.7 * Random Forest + 0.3 * Isolation-Forest percentile, alert at score >= 61 (High band)
  * ROC / PR / confusion-matrix inputs and SHAP values are saved for plots.py

    python evaluate.py --datasets synthetic                       # ~3 min
    python evaluate.py --datasets ieee creditcard --ieee-dir ../data/ieee-fraud-detection --cc-path ../data/creditcard_csv/creditcard.csv

Outputs: outputs/eval/<dataset>.json, outputs/eval/<dataset>_preds.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from explain import base_value, make_explainer, shap_matrix
from features import FEATURES, build_session_features, model_matrix
from ieee_pipeline import EXTRA, available_features, build_ieee_features
from risk_score import AnomalyScaler, band, hybrid_score

SEED = 42
ALPHA, HYBRID_THR = 0.7, 61.0
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "Isolation Forest"]
SUPERVISED_MODELS = MODELS[:4]  # all except Isolation Forest


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data loaders
def load_synthetic(args):
    ev, users = pd.read_csv("outputs/audit_logs.csv"), pd.read_csv("outputs/users.csv")
    f = build_session_features(ev, users)
    return model_matrix(f, FEATURES).reset_index(drop=True), f["is_malicious"].astype(int).reset_index(drop=True), {
        "unit": "session", "description": "synthetic audit logs, 10 behavioural session features"}


def load_ieee(args):
    d = build_ieee_features(args.ieee_dir)
    base = available_features(d)
    X = pd.concat([d[base].fillna(0.0), d[EXTRA].fillna(-1.0)], axis=1).reset_index(drop=True)
    return X, d["isFraud"].astype(int).reset_index(drop=True), {
        "unit": "transaction", "proposal_features": base,
        "description": "IEEE-CIS train_transaction + train_identity; 6 proposal features + 10 raw Vesta columns"}


def load_creditcard(args):
    c = pd.read_csv(args.cc_path)
    n0 = len(c)
    c = c.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    X = c[[f"V{i}" for i in range(1, 29)] + ["Amount"]].copy()
    X["hour"] = (c["Time"] // 3600) % 24
    return X, c["Class"].astype(int), {"unit": "transaction", "duplicates_removed": n0 - len(c),
                                       "description": "Kaggle Credit Card Fraud, V1-V28 + Amount + hour"}


LOADERS = {"synthetic": load_synthetic, "ieee": load_ieee, "creditcard": load_creditcard}


# ----------------------------------------------------------------------------- models & grids
def model_grid(name: str, big: bool):
    if name == "Logistic Regression":
        return (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
                {"logisticregression__C": [0.01, 0.1, 1, 10]})
    if name == "Decision Tree":
        return (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [5, 20, 50]})
    if name == "Random Forest":
        grid = {"n_estimators": [100] if big else [100, 200], "max_depth": [8, 12, 16], "min_samples_leaf": [2, 5]}
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1), grid
    if name == "Gradient Boosting":
        grid = {"max_iter": [200] if big else [100, 200], "max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1]}
        return HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced"), grid
    raise KeyError(name)


def iso_scorer(est, X, y):
    return roc_auc_score(y, -est.score_samples(X))


def metrics(y, score, thr) -> dict:
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC_AUC": roc_auc_score(y, score),
            "PR_AUC": average_precision_score(y, score), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def best_f1_threshold(y, p) -> float:
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.nanargmax(f1))])


# ----------------------------------------------------------------------------- main routine
def run_dataset(name: str, args) -> dict:
    t_all = time.time()
    log(f"=== {name}: loading")
    X, y, meta = LOADERS[name](args)
    cut = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    big = len(Xtr) > args.tune_n
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    if big:   # stratified subsample of the TRAIN period for tuning only; final models use all training rows
        idx = pd.concat([g.sample(frac=args.tune_n / len(Xtr), random_state=SEED) for _, g in ytr.groupby(ytr)]).index
        Xtu, ytu = Xtr.loc[idx], ytr.loc[idx]
    else:
        Xtu, ytu = Xtr, ytr
    info = {"dataset": name, **meta, "n_rows": len(X), "n_train": len(Xtr), "n_test": len(Xte), "n_tuning_rows": len(Xtu),
            "train_positive_rate": float(ytr.mean()), "test_positive_rate": float(yte.mean()),
            "test_positives": int(yte.sum()), "features": list(X.columns)}
    log(f"rows={len(X):,} train={len(Xtr):,} test={len(Xte):,} tuning={len(Xtu):,} pos(train)={ytr.mean():.3%} pos(test)={yte.mean():.3%} test positives={int(yte.sum())}")

    rows, scores, fitted, thresholds = {}, {}, {}, {}
    for m in SUPERVISED_MODELS:
        t = time.time()
        est, grid = model_grid(m, big)
        gs = GridSearchCV(est, grid, scoring="f1", cv=skf, n_jobs=2, refit=False).fit(Xtu, ytu)
        bi = gs.best_index_
        cv_mean, cv_std = float(gs.cv_results_["mean_test_score"][bi]), float(gs.cv_results_["std_test_score"][bi])
        best = clone(est).set_params(**gs.best_params_)
        oof = cross_val_predict(best, Xtu, ytu, cv=skf, method="predict_proba", n_jobs=2)[:, 1]
        thr = best_f1_threshold(ytu, oof)
        final = clone(best).fit(Xtr, ytr)
        if m == "Random Forest":
            final.set_params(n_jobs=2)
        p = final.predict_proba(Xte)[:, 1]
        fitted[m], scores[m], thresholds[m] = final, p, thr
        rows[m] = {"cv_metric": "F1", "cv_mean": cv_mean, "cv_std": cv_std, "best_params": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},
                   "tuned": metrics(yte, p, thr), "at_0.5": metrics(yte, p, 0.5)}
        log(f"{m:20s} cv F1={cv_mean:.3f}+-{cv_std:.3f} best={rows[m]['best_params']} | test F1@thr={rows[m]['tuned']['F1']:.3f} (thr={thr:.2f}) AUC={rows[m]['tuned']['ROC_AUC']:.3f} [{time.time() - t:.0f}s]")

    # Isolation Forest: unsupervised fit, hyper-parameters picked by ROC-AUC on the tuning rows
    t = time.time()
    gs = GridSearchCV(IsolationForest(random_state=SEED, n_jobs=1), {"n_estimators": [100, 200], "max_samples": [256, 0.5]},
                      scoring=iso_scorer, cv=skf, n_jobs=2, refit=False).fit(Xtu, ytu)
    bi = gs.best_index_
    iso = IsolationForest(random_state=SEED, n_jobs=2, **gs.best_params_).fit(Xtr)
    scaler = AnomalyScaler(iso, Xtr)
    a = scaler(Xte)
    thr_if = 100.0 * (1.0 - ytr.mean())
    scores["Isolation Forest"] = a
    thresholds["Isolation Forest"] = thr_if
    rows["Isolation Forest"] = {"cv_metric": "ROC-AUC", "cv_mean": float(gs.cv_results_["mean_test_score"][bi]),
                                "cv_std": float(gs.cv_results_["std_test_score"][bi]), "best_params": gs.best_params_,
                                "tuned": metrics(yte, a, thr_if), "at_0.5": metrics(yte, a, thr_if)}
    log(f"Isolation Forest     cv AUC={rows['Isolation Forest']['cv_mean']:.3f} best={gs.best_params_} | test F1={rows['Isolation Forest']['tuned']['F1']:.3f} AUC={rows['Isolation Forest']['tuned']['ROC_AUC']:.3f} [{time.time() - t:.0f}s]")

    # hybrid risk score and bands
    hy = hybrid_score(scores["Random Forest"], a, ALPHA)
    hyb = metrics(yte, hy, HYBRID_THR)
    bnd = band(hy).values
    bands = {b: {"n": int((bnd == b).sum()), "positives": int(yte.values[bnd == b].sum())} for b in ["Low", "Medium", "High", "Critical"]}

    # ---- Majority Voting (5 models, each votes at its own tuned threshold) ----
    votes = np.zeros(len(Xte), dtype=int)
    vote_detail = {}
    for m in MODELS:
        v = (np.asarray(scores[m]) >= thresholds[m]).astype(int)
        votes += v
        vote_detail[m] = {"threshold": float(thresholds[m]), "votes_fraud": int(v.sum())}
    vote_pred = (votes >= 3).astype(int)
    vote_score = votes / len(MODELS)   # 0.0 to 1.0
    voting_metrics = metrics(yte, vote_score, 0.5)   # score >= 0.5 means 3+ votes
    # Also compute at the hard-vote level directly
    tn, fp, fn, tp = confusion_matrix(yte, vote_pred, labels=[0, 1]).ravel()
    voting_hard = {"Accuracy": accuracy_score(yte, vote_pred), "Precision": precision_score(yte, vote_pred, zero_division=0),
                   "Recall": recall_score(yte, vote_pred), "F1": f1_score(yte, vote_pred),
                   "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    # Agreement with hybrid
    hyb_pred = (hy >= HYBRID_THR).astype(int)
    agreement = float(np.mean(hyb_pred == vote_pred))
    log(f"Majority Voting      F1={voting_hard['F1']:.3f} Precision={voting_hard['Precision']:.3f} Recall={voting_hard['Recall']:.3f} agreement_w_hybrid={agreement:.1%}")

    result = {"info": info, "models": rows,
              "hybrid": {"alpha": ALPHA, "threshold": HYBRID_THR, **hyb}, "bands": bands,
              "majority_voting": {"n_models": len(MODELS), "majority_threshold": 3, **voting_hard,
                                  "vote_detail": vote_detail, "agreement_with_hybrid": agreement}}

    # ablation on IEEE: only the proposal's own features
    if name == "ieee":
        base = meta["proposal_features"]
        rf = clone(fitted["Random Forest"]).set_params(n_jobs=2).fit(Xtr[base], ytr)
        p = rf.predict_proba(Xte[base])[:, 1]
        result["ablation_proposal_features_only"] = {"features": base, "random_forest": metrics(yte, p, 0.5)}
        log(f"ablation (proposal features only) RF AUC={result['ablation_proposal_features_only']['random_forest']['ROC_AUC']:.3f}")

    # SHAP on a random sample of the test period
    t = time.time()
    samp = Xte.sample(min(args.shap_n, len(Xte)), random_state=SEED)
    ex = make_explainer(fitted["Random Forest"])
    sv = shap_matrix(ex, samp)
    log(f"SHAP on {len(samp)} rows [{time.time() - t:.0f}s]")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(args.out) / f"{name}_preds.npz", y_test=yte.values, hybrid=hy, features=np.array(list(X.columns)),
                        shap=sv, shap_x=samp.values, shap_base=base_value(ex),
                        votes=votes, vote_pred=vote_pred,
                        **{f"score_{m}": scores[m] for m in MODELS})
    result["info"]["seconds"] = round(time.time() - t_all)
    (Path(args.out) / f"{name}.json").write_text(json.dumps(result, indent=2, default=float))

    if name == "creditcard":   # model used by the dashboard's Credit Card mode
        Path("models").mkdir(exist_ok=True)
        ref = Xtr.describe().T[["mean", "50%", "std"]].round(3).to_dict("index")
        joblib.dump({"rf": fitted["Random Forest"], "gb": fitted["Gradient Boosting"],
                     "lr": fitted["Logistic Regression"], "dt": fitted["Decision Tree"],
                     "scaler": scaler, "features": list(X.columns), "alpha": ALPHA,
                     "reference": ref, "thresholds": {m: float(thresholds[m]) for m in MODELS}, "mode": "card"},
                    "models/creditcard_model.joblib")
        log("saved models/creditcard_model.joblib")

    if args.mlflow:
        log_mlflow(name, result, Path(args.out))
    log(f"=== {name} done in {time.time() - t_all:.0f}s")
    return result


def log_mlflow(name: str, result: dict, out: Path) -> None:
    try:
        import mlflow
    except ImportError:
        log("mlflow not installed - skipping tracking")
        return
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("risk-scoring-framework")
    for m, r in result["models"].items():
        with mlflow.start_run(run_name=f"{name}-{m}"):
            mlflow.log_params({"dataset": name, "model": m, **{f"hp_{k}": v for k, v in r["best_params"].items()},
                               "n_train": result["info"]["n_train"], "n_test": result["info"]["n_test"]})
            mlflow.log_metrics({f"cv_{r['cv_metric'].lower().replace('-', '_')}_mean": r["cv_mean"], "cv_std": r["cv_std"],
                                **{k.lower(): v for k, v in r["tuned"].items() if isinstance(v, float)}})
    with mlflow.start_run(run_name=f"{name}-hybrid"):
        mlflow.log_params({"dataset": name, "model": "hybrid", "alpha": result["hybrid"]["alpha"], "threshold": result["hybrid"]["threshold"]})
        mlflow.log_metrics({k.lower(): v for k, v in result["hybrid"].items() if isinstance(v, float)})
        mlflow.log_artifact(str(out / f"{name}.json"))
    with mlflow.start_run(run_name=f"{name}-majority-voting"):
        mlflow.log_params({"dataset": name, "model": "majority_voting", "n_models": result["majority_voting"]["n_models"],
                           "majority_threshold": result["majority_voting"]["majority_threshold"]})
        mlflow.log_metrics({k.lower(): v for k, v in result["majority_voting"].items() if isinstance(v, float)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["synthetic"], choices=list(LOADERS))
    ap.add_argument("--ieee-dir", default="../data/ieee-fraud-detection")
    ap.add_argument("--cc-path", default="../data/creditcard_csv/creditcard.csv")
    ap.add_argument("--tune-n", type=int, default=150_000, help="max rows used for GridSearchCV (stratified subsample of train)")
    ap.add_argument("--shap-n", type=int, default=1500)
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--mlflow", action="store_true")
    a = ap.parse_args()
    for d in a.datasets:
        run_dataset(d, a)
