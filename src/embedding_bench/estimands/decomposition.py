"""Q/M Brier decomposition without forcing finite-sample residual to zero."""

from __future__ import annotations

import numpy as np

from .brier import weighted_brier


def qm_decomposition(correctness: np.ndarray, target_mapping: np.ndarray, source_calibrator: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    correctness = np.asarray(correctness, float)
    target_mapping = np.asarray(target_mapping, float)
    source_calibrator = np.asarray(source_calibrator, float)
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    q = float(np.sum(weights * (correctness - target_mapping) ** 2))
    m = float(np.sum(weights * (target_mapping - source_calibrator) ** 2))
    loss = weighted_brier(correctness, source_calibrator, weights)
    residual = loss - q - m
    return {"Q_B": q, "M_A_to_B": m, "L_B": loss, "R_decomp": residual, "relative_abs_residual": abs(residual) / loss if loss > 0 else float("nan")}


def quadrant(q: float, m: float, q_threshold: float = 0.16, m_threshold: float = 0.01) -> str:
    """Frozen synthetic quadrant cut-points, separate for Brier-scale Q and M."""
    return f"{'high' if q >= q_threshold else 'low'}_Q_{'high' if m >= m_threshold else 'low'}_M"
