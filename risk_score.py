"""
Hybrid 0-100 risk score + four risk bands (proposal section 7.2).

    RiskScore = alpha * P_supervised + (1 - alpha) * A_unsupervised          (both on a 0-100 scale)

P_supervised   : calibrated-ish probability from the supervised model, predict_proba(X)[:, 1] * 100
A_unsupervised : Isolation Forest anomaly score mapped to 0-100 by its percentile rank on TRAIN data
                 (so 90 means "more anomalous than 90% of training sessions").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [(0, 30, "Low"), (31, 60, "Medium"), (61, 85, "High"), (86, 100, "Critical")]
BAND_ACTION = {"Low": "No action", "Medium": "Monitor / periodic review", "High": "Immediate analyst review",
               "Critical": "Alert and escalate to security team"}


class AnomalyScaler:
    """Maps IsolationForest outputs to 0-100 using the training-set distribution (percentile rank)."""

    def __init__(self, iso, X_train):
        self.iso = iso
        self.ref = np.sort(-iso.score_samples(X_train))      # higher = more anomalous

    def __call__(self, X) -> np.ndarray:
        return 100.0 * np.searchsorted(self.ref, -self.iso.score_samples(X), side="right") / len(self.ref)


def hybrid_score(p_supervised: np.ndarray, a_unsupervised: np.ndarray, alpha: float = 0.7) -> np.ndarray:
    return np.clip(alpha * 100.0 * np.asarray(p_supervised) + (1 - alpha) * np.asarray(a_unsupervised), 0, 100)


def band(score: np.ndarray | pd.Series) -> pd.Series:
    s = np.asarray(score, dtype=float)
    out = np.full(len(s), "Critical", dtype=object)
    out[s <= 85.999] = "High"
    out[s <= 60.999] = "Medium"
    out[s <= 30.999] = "Low"
    return pd.Series(out)
