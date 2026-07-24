"""Strictly positive-slope transported logistic calibrator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


EPSILON = 1e-6


def logit_clipped(score: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(score, dtype=float), EPSILON, 1.0 - EPSILON)
    return np.log(value / (1.0 - value))


@dataclass(frozen=True)
class MonotoneLogisticCalibrator:
    a: float
    b: float
    transform: str
    mean: float | None = None
    sd: float | None = None
    objective: str = "brier"

    def transformed(self, score: np.ndarray) -> np.ndarray:
        if self.transform == "msp_logit":
            return logit_clipped(score)
        if self.transform == "margin_standardized":
            if self.mean is None or self.sd is None:
                raise ValueError("margin calibrator lacks standardization parameters")
            return (np.asarray(score, dtype=float) - self.mean) / self.sd
        raise ValueError(self.transform)

    def predict(self, score: np.ndarray) -> np.ndarray:
        linear = self.a * self.transformed(score) + self.b
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(linear, -35.0, 35.0))), EPSILON, 1.0 - EPSILON)


def fit_monotone_logistic(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray, score_name: str) -> tuple[MonotoneLogisticCalibrator, dict[str, object]]:
    score = np.asarray(score, dtype=float)
    correctness = np.asarray(correctness, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    if score_name == "msp":
        transform, mean, sd, objective = "msp_logit", None, None, "brier"
        x = logit_clipped(score)
    elif score_name == "margin":
        transform, mean, sd, objective = "margin_standardized", float(np.sum(weights * score)), float(np.sqrt(np.sum(weights * (score - np.sum(weights * score)) ** 2))), "log_loss"
        sd = max(sd, EPSILON)
        x = (score - mean) / sd
    else:
        raise ValueError(f"unknown score: {score_name}")

    def loss(parameters: np.ndarray) -> float:
        slope = EPSILON + np.exp(parameters[0])
        prediction = 1.0 / (1.0 + np.exp(-np.clip(slope * x + parameters[1], -35.0, 35.0)))
        if objective == "brier":
            return float(np.sum(weights * (correctness - prediction) ** 2))
        return float(-np.sum(weights * (correctness * np.log(np.clip(prediction, EPSILON, 1 - EPSILON)) + (1 - correctness) * np.log(np.clip(1 - prediction, EPSILON, 1 - EPSILON)))))

    result = minimize(loss, np.array([0.0, 0.0]), method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 1000})
    calibrator = MonotoneLogisticCalibrator(float(EPSILON + np.exp(result.x[0])), float(result.x[1]), transform, mean, sd, objective)
    return calibrator, {"optimization_method": "L-BFGS-B", "objective": objective, "objective_value": float(result.fun), "converged": bool(result.success), "message": str(result.message)}
