"""Deterministic weighted rank metrics on raw, uncalibrated scores."""

from __future__ import annotations

import numpy as np


def weighted_auroc(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray) -> float:
    score, correctness, weights = (np.asarray(value) for value in (score, correctness, weights))
    positive = weights * correctness
    negative = weights * (1 - correctness)
    if positive.sum() <= 0 or negative.sum() <= 0:
        return float("nan")
    # Ascending score groups: each positive is credited with all lower-score
    # negatives plus one half of tied negatives.  This is O(n log n), unlike a
    # materialized pairwise matrix, and is numerically identical to the usual
    # weighted Mann--Whitney definition.
    order = np.argsort(score, kind="mergesort")
    ordered_score, ordered_positive, ordered_negative = score[order], positive[order], negative[order]
    starts = np.r_[0, np.flatnonzero(ordered_score[1:] != ordered_score[:-1]) + 1]
    group_positive = np.add.reduceat(ordered_positive, starts)
    group_negative = np.add.reduceat(ordered_negative, starts)
    negative_before = np.r_[0.0, np.cumsum(group_negative)[:-1]]
    credit = float(np.sum(group_positive * (negative_before + 0.5 * group_negative)))
    return float(credit / (positive.sum() * negative.sum()))


def weighted_average_precision(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray) -> float:
    score, correctness, weights = (np.asarray(value) for value in (score, correctness, weights))
    if np.sum(weights * correctness) <= 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y, w = correctness[order], weights[order]
    cumulative_true = np.cumsum(w * y)
    precision = cumulative_true / np.cumsum(w)
    return float(np.sum(precision * w * y) / cumulative_true[-1])


def risk_coverage_curve(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tie-grouped step curve, high raw score accepted first, right endpoints."""
    score, correctness, weights = (np.asarray(value) for value in (score, correctness, weights))
    order = np.argsort(-score, kind="mergesort")
    s, error, w = score[order], 1 - correctness[order], weights[order]
    total = w.sum()
    endpoints = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    cumulative_weight = np.cumsum(w)[endpoints]
    cumulative_error = np.cumsum(w * error)[endpoints]
    coverage = np.r_[0.0, cumulative_weight / total]
    risk = np.r_[0.0, cumulative_error / cumulative_weight]
    return coverage, risk


def weighted_aurc(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray) -> float:
    coverage, risk = risk_coverage_curve(score, correctness, weights)
    # Frozen convention: tie-grouped right-endpoint step integral; no arbitrary
    # cell ordering within ties. The zero-coverage point has zero area.
    return float(np.sum(np.diff(coverage) * risk[1:]))


def perfect_ranking_aurc(correctness: np.ndarray, weights: np.ndarray) -> float:
    correctness = np.asarray(correctness, int)
    # A perfect ranking places all correct cells ahead of all errors.  Its
    # within-outcome order is deterministic record order solely to avoid an
    # artificial tie-group penalty in the counterfactual baseline.
    tie_break = (len(correctness) - np.arange(len(correctness))) * 1e-12
    return weighted_aurc(correctness.astype(float) + tie_break, correctness, weights)


def rank_endpoints(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    aurc = weighted_aurc(score, correctness, weights)
    perfect = perfect_ranking_aurc(correctness, weights)
    return {"auroc": weighted_auroc(score, correctness, weights), "average_precision": weighted_average_precision(score, correctness, weights), "aurc": aurc, "perfect_ranking_aurc": perfect, "excess_aurc": aurc - perfect}
