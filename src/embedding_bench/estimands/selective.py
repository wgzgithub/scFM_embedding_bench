"""Frozen source threshold and paired target/source selective-risk reporting."""

from __future__ import annotations

import numpy as np


def source_coverage_threshold(score: np.ndarray, weights: np.ndarray, target_coverage: float = 0.80) -> float:
    order = np.argsort(-np.asarray(score, float), kind="mergesort")
    sorted_score = np.asarray(score, float)[order]
    sorted_weight = np.asarray(weights, float)[order]
    index = int(np.searchsorted(np.cumsum(sorted_weight) / sorted_weight.sum(), target_coverage, side="left"))
    return float(sorted_score[index])


def coverage_and_risk(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray, threshold: float) -> dict[str, float]:
    selected = np.asarray(score, float) >= threshold
    weights = np.asarray(weights, float)
    coverage = float(weights[selected].sum() / weights.sum())
    risk = float(np.sum(weights[selected] * (1 - np.asarray(correctness, float)[selected])) / weights[selected].sum()) if selected.any() else float("nan")
    return {"coverage": coverage, "risk": risk, "threshold": float(threshold)}
