"""
95% bootstrap confidence intervals for the held-out test metrics (F1 and ROC-AUC) of every model, using the saved
predictions in outputs/eval/<dataset>_preds.npz and the operating thresholds in outputs/eval/<dataset>.json.

Rows of the test period are resampled with replacement (B = 500). This captures sampling noise of the single time-ordered
split only; it does not capture variation from re-training or from a different time period.

    python bootstrap_ci.py synthetic ieee creditcard
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

EVAL = Path("outputs/eval")
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "Isolation Forest"]


def main(datasets, B=500, seed=42):
    rng = np.random.default_rng(seed)
    for ds in datasets:
        if not (EVAL / f"{ds}_preds.npz").exists():
            print("skip", ds)
            continue
        res = json.loads((EVAL / f"{ds}.json").read_text())
        z = np.load(EVAL / f"{ds}_preds.npz", allow_pickle=True)
        y = z["y_test"]
        n = len(y)
        scores = {m: z[f"score_{m}"] for m in MODELS if f"score_{m}" in z}
        scores["Hybrid"] = z["hybrid"]
        if "votes" in z:
            scores["Majority Voting"] = z["votes"] / len(MODELS)   # fraction 0-1 so threshold = 0.5 means 3+ votes
        thr = {m: res["models"][m]["tuned"]["threshold"] for m in MODELS if m in scores}
        thr["Hybrid"] = res["hybrid"]["threshold"]
        if "Majority Voting" in scores:
            thr["Majority Voting"] = 0.5
        out = {m: {"F1": [], "ROC_AUC": []} for m in scores}
        for _ in range(B):
            idx = rng.integers(0, n, n)
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            for m, s in scores.items():
                sb = s[idx]
                out[m]["F1"].append(f1_score(yb, sb >= thr[m]))
                out[m]["ROC_AUC"].append(roc_auc_score(yb, sb))
        ci = {m: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()} for m, d in out.items()}
        (EVAL / f"{ds}_ci.json").write_text(json.dumps(ci, indent=2))
        print(ds, {m: (round(c["F1"][0], 3), round(c["F1"][1], 3)) for m, c in ci.items()})


if __name__ == "__main__":
    main(sys.argv[1:] or ["synthetic", "ieee", "creditcard"])
