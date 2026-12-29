"""Platt maps on logit(MSP), optionally conditioned on the predicted class.

These calibrators take only the score and the *predicted* class, both of which are
available at deployment.  The true class is never an input.  Within one predicted class
every map is strictly increasing in MSP; across classes the maps differ, so the
class-conditional variants are rank-changing repairs, not mapping-only ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

LOGIT_EPS = 1e-6
_Z_CLIP = 35.0


def logit_clip(probability: np.ndarray, eps: float = LOGIT_EPS) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -_Z_CLIP, _Z_CLIP)))


def _normalise(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if not np.isfinite(total) or total <= 0 or np.any(w < 0):
        raise ValueError("weights must be finite, non-negative and have positive sum")
    return w / total


@dataclass(frozen=True)
class PlattMap:
    """p = sigmoid(a * z + b), a > 0."""

    a: float
    b: float

    def predict(self, z: np.ndarray) -> np.ndarray:
        p = _sigmoid(self.a * np.asarray(z, dtype=np.float64) + self.b)
        return np.clip(p, LOGIT_EPS, 1.0 - LOGIT_EPS)


def fit_platt(z: np.ndarray, correctness: np.ndarray, weights: np.ndarray, reg_eps: float = 1e-4) -> PlattMap:
    """Weighted-NLL Platt fit with a tiny ridge towards the identity map (a=1, b=0).

    The slope is parametrised as a = exp(u), which keeps it positive.
    """
    z = np.asarray(z, dtype=np.float64)
    c = np.asarray(correctness, dtype=np.float64)
    w = _normalise(weights)
    n_eff = 1.0 / float(np.sum(w * w))
    reg = reg_eps / n_eff

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        u, b = float(params[0]), float(params[1])
        a = np.exp(u)
        p = _sigmoid(a * z + b)
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        nll = -float(np.sum(w * (c * np.log(pc) + (1.0 - c) * np.log(1.0 - pc))))
        pen = 0.5 * reg * ((a - 1.0) ** 2 + b * b)
        diff = w * (p - c)
        grad_u = float(a * np.sum(diff * z) + reg * (a - 1.0) * a)
        grad_b = float(np.sum(diff) + reg * b)
        return nll + pen, np.array([grad_u, grad_b])

    res = minimize(
        objective,
        np.zeros(2),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-4.0, 4.0), (-10.0, 10.0)],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return PlattMap(float(np.exp(res.x[0])), float(res.x[1]))


@dataclass(frozen=True)
class ClassConditionalPlatt:
    """Per-predicted-class Platt maps with a global Platt fallback."""

    global_map: PlattMap
    class_maps: dict[str, PlattMap] = field(default_factory=dict)

    @property
    def fitted_classes(self) -> frozenset[str]:
        return frozenset(self.class_maps)

    def predict(self, z: np.ndarray, predicted_class: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        pred = np.asarray(predicted_class).astype(str)
        out = self.global_map.predict(z)
        for cls, mapping in self.class_maps.items():
            mask = pred == cls
            if np.any(mask):
                out[mask] = mapping.predict(z[mask])
        return out


def fit_class_conditional_platt(
    z: np.ndarray,
    correctness: np.ndarray,
    weights: np.ndarray,
    predicted_class: np.ndarray,
    *,
    min_cells: int = 20,
    reg_eps: float = 1e-4,
) -> ClassConditionalPlatt:
    """Fit one Platt map per predicted class that has >= min_cells cells and both outcomes.

    Every other class (including classes absent from the fitting data) falls back to the
    global map fitted on all fitting cells.
    """
    z = np.asarray(z, dtype=np.float64)
    c = np.asarray(correctness, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    pred = np.asarray(predicted_class).astype(str)
    global_map = fit_platt(z, c, w, reg_eps=reg_eps)
    class_maps: dict[str, PlattMap] = {}
    for cls in np.unique(pred):
        mask = pred == cls
        if int(mask.sum()) < min_cells or np.unique(c[mask]).size < 2 or float(np.sum(w[mask])) <= 0:
            continue
        class_maps[str(cls)] = fit_platt(z[mask], c[mask], w[mask], reg_eps=reg_eps)
    return ClassConditionalPlatt(global_map, class_maps)


@dataclass(frozen=True)
class HierarchicalClassPlatt:
    """p = sigmoid(a * z + b + delta_k); unseen classes get delta = 0."""

    a: float
    b: float
    deltas: dict[str, float] = field(default_factory=dict)

    def predict(self, z: np.ndarray, predicted_class: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        pred = np.asarray(predicted_class).astype(str)
        offset = np.array([self.deltas.get(cls, 0.0) for cls in pred], dtype=np.float64)
        p = _sigmoid(self.a * z + self.b + offset)
        return np.clip(p, LOGIT_EPS, 1.0 - LOGIT_EPS)


def fit_hierarchical_class_platt(
    z: np.ndarray,
    correctness: np.ndarray,
    weights: np.ndarray,
    predicted_class: np.ndarray,
    *,
    lam: float = 5.0,
    reg_eps: float = 1e-4,
) -> HierarchicalClassPlatt:
    """Shared slope and intercept plus L2-shrunk per-class intercept offsets."""
    z = np.asarray(z, dtype=np.float64)
    c = np.asarray(correctness, dtype=np.float64)
    w = _normalise(weights)
    pred = np.asarray(predicted_class).astype(str)
    classes, idx = np.unique(pred, return_inverse=True)
    k = len(classes)
    n_eff = 1.0 / float(np.sum(w * w))
    reg_g = reg_eps / n_eff
    reg_c = lam / n_eff

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        u, b = float(params[0]), float(params[1])
        d = params[2:]
        a = np.exp(u)
        p = _sigmoid(a * z + b + d[idx])
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        nll = -float(np.sum(w * (c * np.log(pc) + (1.0 - c) * np.log(1.0 - pc))))
        pen = 0.5 * reg_g * ((a - 1.0) ** 2 + b * b) + 0.5 * reg_c * float(np.sum(d * d))
        diff = w * (p - c)
        grad_u = float(a * np.sum(diff * z) + reg_g * (a - 1.0) * a)
        grad_b = float(np.sum(diff) + reg_g * b)
        grad_d = np.bincount(idx, weights=diff, minlength=k) + reg_c * d
        return nll + pen, np.r_[grad_u, grad_b, grad_d]

    res = minimize(
        objective,
        np.zeros(2 + k),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-4.0, 4.0), (-10.0, 10.0)] + [(-5.0, 5.0)] * k,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    deltas = {str(cls): float(v) for cls, v in zip(classes, res.x[2:])}
    return HierarchicalClassPlatt(float(np.exp(res.x[0])), float(res.x[1]), deltas)
