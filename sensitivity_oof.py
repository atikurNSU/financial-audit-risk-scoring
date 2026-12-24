"""
Sensitivity of the hybrid score to alpha and to the alert line, measured on the TRAINING period only.

For each dataset this rebuilds the same tuning rows as evaluate.py (stratified subsample of the first 80% in time when
the training period is larger than --tune-n), then makes out-of-fold (5-fold) predictions:
  * Random Forest probability with the tuned hyper-parameters from outputs/eval/<dataset>.json
  * Isolation Forest anomaly percentile, refitted on each training fold and scored on the held-out fold
and sweeps alpha (alert at 61) and the alert line (alpha = 0.7). The test period is never touched here.

    python sensitivity_oof.py --ieee-dir ../data/ieee-fraud-detection --cc-path ../data/creditcard_csv/creditcard.csv
Writes outputs/eval/sensitivity_oof.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from evaluate import LOADERS, SEED
from risk_score import AnomalyScaler

ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)
LINES = np.arange(30, 91)


def oof_scores(X, y, rf_params, if_params):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p, a = np.zeros(len(X)), np.zeros(len(X))
    rf = RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=2, **rf_params)
    for tr, va in skf.split(X, y):
        m = clone(rf).fit(X.iloc[tr], y.iloc[tr])
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
        iso = IsolationForest(random_state=SEED, n_jobs=2, **if_params).fit(X.iloc[tr])
        a[va] = AnomalyScaler(iso, X.iloc[tr])(X.iloc[va])
    return p, a


def sweep(y, p, a):
    f_alpha = {float(al): float(f1_score(y, (al * 100 * p + (1 - al) * a) >= 61)) for al in ALPHAS}
    s = 0.7 * 100 * p + 0.3 * a
    f_line = {int(t): float(f1_score(y, s >= t)) for t in LINES}
    best_alpha = max(f_alpha, key=f_alpha.get)
    best_line = max(f_line, key=f_line.get)
    return {"f1_by_alpha_at_61": f_alpha, "f1_by_line_at_alpha_0.7": f_line,
            "best_alpha": best_alpha, "best_alpha_f1": f_alpha[best_alpha], "f1_alpha_0.7": f_alpha[0.7],
            "best_line": best_line, "best_line_f1": f_line[best_line], "f1_line_61": f_line[61]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ieee-dir")
    ap.add_argument("--cc-path")
    ap.add_argument("--tune-n", type=int, default=150_000)
    ap.add_argument("--datasets", default="synthetic,ieee,creditcard")
    args = ap.parse_args()
    out = Path("outputs/eval/sensitivity_oof.json")
    res = json.loads(out.read_text()) if out.exists() else {}
    for name in args.datasets.split(","):
        t = time.time()
        X, y, _ = LOADERS[name](args)
        cut = int(len(X) * 0.8)
        Xtr, ytr = X.iloc[:cut], y.iloc[:cut]
        if len(Xtr) > args.tune_n:
            idx = pd.concat([g.sample(frac=args.tune_n / len(Xtr), random_state=SEED) for _, g in ytr.groupby(ytr)]).index
            Xtu, ytu = Xtr.loc[idx].reset_index(drop=True), ytr.loc[idx].reset_index(drop=True)
        else:
            Xtu, ytu = Xtr.reset_index(drop=True), ytr.reset_index(drop=True)
        ev = json.loads(Path(f"outputs/eval/{name}.json").read_text())
        p, a = oof_scores(Xtu, ytu, ev["models"]["Random Forest"]["best_params"], ev["models"]["Isolation Forest"]["best_params"])
        res[name] = {"n_rows": len(Xtu), "positives": int(ytu.sum()), **sweep(ytu.values, p, a), "seconds": round(time.time() - t)}
        out.write_text(json.dumps(res, indent=1))
        r = res[name]
        print(f"{name}: rows={len(Xtu):,} best alpha={r['best_alpha']} (F1 {r['best_alpha_f1']:.4f}) vs 0.7 ({r['f1_alpha_0.7']:.4f}); "
              f"best line={r['best_line']} (F1 {r['best_line_f1']:.4f}) vs 61 ({r['f1_line_61']:.4f}) [{r['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
