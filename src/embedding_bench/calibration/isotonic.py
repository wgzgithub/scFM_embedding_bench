"""Weighted isotonic correctness estimator."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .monotone_logistic import EPSILON


def fit_isotonic(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray) -> tuple[IsotonicRegression, dict[str, object]]:
    model = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=EPSILON, y_max=1.0 - EPSILON)
    model.fit(np.asarray(score, float), np.asarray(correctness, float), sample_weight=np.asarray(weights, float))
    return model, {"ties": "pooled_by_sklearn_isotonic", "out_of_range": "clip", "increasing": True}
