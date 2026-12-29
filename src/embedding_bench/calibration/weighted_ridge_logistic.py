"""Shared deterministic weighted ridge-logistic mappings for Phase-3 probes."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


EPSILON = 1e-6
Z_MIN = float(np.log(EPSILON / (1.0 - EPSILON)))
Z_MAX = float(np.log((1.0 - EPSILON) / EPSILON))
ESTIMATORS = ("PLATT_LOGIT_RIDGE_C1", "BETA_CALIBRATION_RIDGE_C1", "LOW_DF_SPLINE_RIDGE_C1")


def clipped_logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), EPSILON, 1.0 - EPSILON)
    return np.log(p / (1.0 - p))


def _spline_basis(z: np.ndarray) -> np.ndarray:
    """Fixed cubic B-spline: three uniform knots on [logit(eps), logit(1-eps)]."""
    knot_vector = np.array([Z_MIN, Z_MIN, Z_MIN, Z_MIN, 0.0, Z_MAX, Z_MAX, Z_MAX, Z_MAX], dtype=float)
    basis = BSpline.design_matrix(np.clip(np.asarray(z, float), Z_MIN, Z_MAX), knot_vector, 3, extrapolate=False).toarray()
    return basis[:, 1:]


def estimator_features(estimator_id: str, probability: np.ndarray) -> np.ndarray:
    """Return only the pre-specified estimator features; no data-adaptive fit."""
    p = np.clip(np.asarray(probability, dtype=float), EPSILON, 1.0 - EPSILON)
    if estimator_id == "PLATT_LOGIT_RIDGE_C1":
        return clipped_logit(p)[:, None]
    if estimator_id == "BETA_CALIBRATION_RIDGE_C1":
        return np.column_stack([np.log(p), -np.log1p(-p)])
    if estimator_id == "LOW_DF_SPLINE_RIDGE_C1":
        return _spline_basis(clipped_logit(p))
    raise ValueError(f"unknown estimator: {estimator_id}")


@dataclass(frozen=True)
class RidgeLogisticMapping:
    estimator_id: str
    coefficients: np.ndarray
    intercept: float
    constant_probability: float | None

    def predict(self, probability: np.ndarray) -> np.ndarray:
        if self.constant_probability is not None:
            return np.full(len(np.asarray(probability)), self.constant_probability, dtype=float)
        linear = self.intercept + estimator_features(self.estimator_id, probability) @ self.coefficients
        return np.clip(expit(np.clip(linear, -35.0, 35.0)), EPSILON, 1.0 - EPSILON)


def fit_weighted_ridge_logistic(
    estimator_id: str,
    probability: np.ndarray,
    correctness: np.ndarray,
    weights: np.ndarray,
    *,
    c: float = 1.0,
    max_iter: int = 2000,
    tol: float = 1e-10,
    warm_start_from: RidgeLogisticMapping | None = None,
) -> tuple[RidgeLogisticMapping | None, dict[str, object]]:
    """Fit all candidate mappings through one weighted L2 logistic core.

    Sample weights are normalized to the number of fit cells.  sklearn's
    ``C=1`` convention is used consistently for every candidate; its intercept
    is not penalized under the lbfgs solver.
    """
    return fit_weighted_ridge_logistic_features(
        estimator_id,
        estimator_features(estimator_id, probability),
        correctness,
        weights,
        c=c,
        max_iter=max_iter,
        tol=tol,
        warm_start_from=warm_start_from,
    )


def fit_weighted_ridge_logistic_features(
    estimator_id: str,
    features: np.ndarray,
    correctness: np.ndarray,
    weights: np.ndarray,
    *,
    c: float = 1.0,
    max_iter: int = 2000,
    tol: float = 1e-10,
    warm_start_from: RidgeLogisticMapping | None = None,
) -> tuple[RidgeLogisticMapping | None, dict[str, object]]:
    """Shared ridge-logistic core accepting precomputed fixed features."""
    y = np.asarray(correctness, dtype=int)
    raw_weight = np.asarray(weights, dtype=float)
    if len(y) == 0 or len(raw_weight) != len(y) or not np.isfinite(raw_weight).all() or raw_weight.sum() <= 0:
        return None, {"fit_status": "FIT_FAILED", "warning_code": "INVALID_TRAINING_WEIGHTS", "retry_used": False}
    w = raw_weight * (len(raw_weight) / raw_weight.sum())
    weighted_correct = float(np.sum(w * y))
    if np.unique(y).size == 1:
        constant = (weighted_correct + 0.5) / (float(np.sum(w)) + 1.0)
        return RidgeLogisticMapping(estimator_id, np.empty(0), 0.0, float(constant)), {
            "fit_status": "DEGENERATE_SINGLE_CLASS_FALLBACK",
            "warning_code": "SINGLE_CORRECTNESS_CLASS",
            "retry_used": False,
            "iterations": 0,
            "feature_rank": 0,
        }
    x = np.asarray(features, dtype=float)
    if not np.isfinite(x).all():
        return None, {"fit_status": "FIT_FAILED", "warning_code": "NONFINITE_FEATURES", "retry_used": False}
    # The three frozen transforms have analytically independent columns for a
    # nonconstant score.  This inexpensive condition catches the only possible
    # rank failure here (a degenerate constant column) without an O(n*d^2) SVD
    # inside every one of the 273,000 finite-budget fits.
    rank_deficient = bool(np.any(np.ptp(x, axis=0) <= 1e-12))
    retry_used = bool(rank_deficient)
    iterations = 0
    warning_code = "RANK_DEFICIENT_RETRY" if rank_deficient else ""
    for attempt, iteration_limit in enumerate((max_iter, 5000)):
        if attempt == 1 and not retry_used:
            break
        use_warm_start = (
            warm_start_from is not None
            and warm_start_from.constant_probability is None
            and len(warm_start_from.coefficients) == x.shape[1]
        )
        # The default L2 penalty works across scikit-learn versions, including
        # releases that no longer accept the penalty keyword.
        model = LogisticRegression(
            C=float(c), fit_intercept=True, solver="lbfgs",
            max_iter=int(iteration_limit), tol=float(tol), random_state=0,
            warm_start=use_warm_start,
        )
        if use_warm_start:
            # ``LogisticRegression`` accepts its own previous coefficient
            # state when warm_start=True.  This is an optimization-path hint,
            # not a data- or result-dependent parameter: the penalized
            # objective, C, tolerance and LBFGS solver remain identical.
            model.classes_ = np.array([0, 1], dtype=int)
            model.coef_ = warm_start_from.coefficients.reshape(1, -1).copy()
            model.intercept_ = np.array([warm_start_from.intercept], dtype=float)
            model.n_features_in_ = int(x.shape[1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y, sample_weight=w)
        iterations = int(model.n_iter_[0])
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        if converged and not rank_deficient:
            return RidgeLogisticMapping(estimator_id, model.coef_[0].astype(float), float(model.intercept_[0]), None), {
                "fit_status": "PASS", "warning_code": warning_code, "retry_used": retry_used,
                "iterations": iterations, "feature_rank": int(x.shape[1]),
            }
        retry_used = True
        warning_code = "RANK_DEFICIENT_RETRY" if rank_deficient else "NONCONVERGENCE_RETRY"
    return None, {
        "fit_status": "FIT_FAILED",
        "warning_code": "RANK_DEFICIENT" if rank_deficient else "NONCONVERGENCE_AFTER_RETRY",
        "retry_used": retry_used, "iterations": iterations, "feature_rank": int(x.shape[1]),
    }


def monotonicity_diagnostic(mapping: RidgeLogisticMapping, *, points: int = 1001) -> dict[str, object]:
    grid = np.linspace(EPSILON, 1.0 - EPSILON, int(points))
    prediction = mapping.predict(grid)
    delta = np.diff(prediction)
    return {
        "mapping_monotone_nondecreasing": bool(np.all(delta >= -1e-12)),
        "maximum_negative_slope": float(np.min(delta)) if len(delta) else 0.0,
        "monotonicity_violation_count": int(np.sum(delta < -1e-12)),
    }
