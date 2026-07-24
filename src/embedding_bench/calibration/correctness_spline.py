"""Natural-cubic-spline logistic correctness estimator with fixed L2 penalty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from patsy import build_design_matrices, dmatrix
from scipy.optimize import minimize

from .monotone_logistic import EPSILON


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Left-continuous weighted empirical quantile with deterministic sorting."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    order = np.argsort(values, kind="mergesort")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) / np.sum(weights)
    return np.interp(np.asarray(quantiles, float), cumulative, values, left=values[0], right=values[-1])


@dataclass
class SplineCorrectnessEstimator:
    design_info: object
    basis_mean: np.ndarray
    basis_sd: np.ndarray
    coefficients: np.ndarray
    knots: dict[str, list[float]]
    penalty: float
    converged: bool

    def predict(self, score: np.ndarray) -> np.ndarray:
        basis = np.asarray(build_design_matrices([self.design_info], {"score": np.asarray(score, float)})[0])
        standardized = (basis - self.basis_mean) / self.basis_sd
        linear = self.coefficients[0] + standardized @ self.coefficients[1:]
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(linear, -35, 35))), EPSILON, 1.0 - EPSILON)


def fit_spline(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray, penalty: float = 1.0) -> SplineCorrectnessEstimator:
    score = np.asarray(score, float)
    correctness = np.asarray(correctness, float)
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    knot_values = weighted_quantile(score, weights, np.array([0.01, 0.25, 0.5, 0.75, 0.99]))
    # Ensure patsy receives strictly ordered boundary/interior knots on compact support.
    lower, *internal, upper = knot_values.tolist()
    if not (lower < internal[0] < internal[1] < internal[2] < upper):
        lower, upper = float(np.min(score) - 1e-8), float(np.max(score) + 1e-8)
        internal = np.quantile(score, [0.25, 0.5, 0.75]).tolist()
    formula = (
        "cr(score, knots=["
        + ", ".join(repr(float(value)) for value in internal)
        + f"], lower_bound={float(lower)!r}, upper_bound={float(upper)!r}) - 1"
    )
    basis = dmatrix(formula, {"score": score}, return_type="dataframe")
    raw = np.asarray(basis, float)
    mean = np.sum(raw * weights[:, None], axis=0)
    sd = np.sqrt(np.sum(weights[:, None] * (raw - mean) ** 2, axis=0))
    sd = np.where(sd < 1e-12, 1.0, sd)
    standardized = (raw - mean) / sd
    design = np.c_[np.ones(len(score)), standardized]

    def objective(coefficient: np.ndarray) -> float:
        prediction = 1.0 / (1.0 + np.exp(-np.clip(design @ coefficient, -35, 35)))
        logloss = -np.sum(weights * (correctness * np.log(np.clip(prediction, EPSILON, 1 - EPSILON)) + (1 - correctness) * np.log(np.clip(1 - prediction, EPSILON, 1 - EPSILON))))
        # The likelihood is normalized by analysis weights.  Preserve the
        # protocol's fixed lambda=1 on the corresponding summed-likelihood
        # scale by dividing the penalty by Kish effective sample size.
        effective_n = 1.0 / np.sum(weights**2)
        return float(logloss + 0.5 * penalty * np.sum(coefficient[1:] ** 2) / effective_n)

    outcome = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 1000})
    return SplineCorrectnessEstimator(basis.design_info, mean, sd, outcome.x, {"boundary": [lower, upper], "internal": internal}, penalty, bool(outcome.success))
