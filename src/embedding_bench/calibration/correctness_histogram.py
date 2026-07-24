"""Protocol v1.0.1 donor-aware histogram correctness estimator.

The histogram is a sensitivity estimator.  Edges are learned from inner-source
scores once per outer fold and then reused for both domains.  Within each bin,
donors are equal: each donor contributes one beta-binomial posterior mean when
that donor has at least one cell in the bin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


HISTOGRAM_PROTOCOL_VERSION = "phase3-statistical-protocol-1.0.1"
HISTOGRAM_PRIOR_ALPHA = 1.0
HISTOGRAM_PRIOR_BETA = 1.0
BIN_COUNT = 5


class HistogramPriorError(ValueError):
    """Raised when a caller attempts to change the frozen Beta(1,1) prior."""


# Kept as a compatibility name for code that imported the v1.0 unresolved
# parameter exception.  v1.0.1 resolves the parameter, so this is now a
# configuration error rather than an unresolved-protocol state.
UnresolvedBetaPriorError = HistogramPriorError


def histogram_bin_index(score: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return bins for ``(-inf,q1],(q1,q2],...,(q4,inf)``.

    ``side='left'`` is important: a score exactly equal to q_j belongs to the
    interval ending at q_j.  The infinite outer edges make out-of-range finite
    scores deterministic members of the first or last bin.
    """
    edges = np.asarray(edges, dtype=float)
    if edges.shape != (6,) or not np.isneginf(edges[0]) or not np.isposinf(edges[-1]) or np.any(np.diff(edges[1:-1]) < 0):
        raise ValueError("edges must be [-inf,q1,q2,q3,q4,inf] with ordered quantiles")
    values = np.asarray(score, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("histogram scores must be finite")
    return np.clip(np.searchsorted(edges[1:-1], values, side="left"), 0, BIN_COUNT - 1).astype(np.int64)


@dataclass(frozen=True)
class HistogramCorrectnessEstimator:
    domain: str
    edges: np.ndarray
    probabilities: np.ndarray
    donor_counts: np.ndarray
    cell_counts: np.ndarray
    correct_counts: np.ndarray
    estimable: np.ndarray
    prior_alpha: float = HISTOGRAM_PRIOR_ALPHA
    prior_beta: float = HISTOGRAM_PRIOR_BETA
    protocol_version: str = HISTOGRAM_PROTOCOL_VERSION
    donor_bin_summary: pd.DataFrame | None = None
    bin_summary: pd.DataFrame | None = None

    def predict(self, score: np.ndarray) -> np.ndarray:
        index = histogram_bin_index(score, self.edges)
        result = np.full(index.shape, np.nan, dtype=float)
        valid = self.estimable[index]
        result[valid] = self.probabilities[index[valid]]
        return result

    @property
    def all_bins_estimable(self) -> bool:
        return bool(np.all(self.estimable))


def histogram_edges_from_source(score: np.ndarray, weights: np.ndarray, weighted_quantile) -> np.ndarray:
    """Freeze q20/q40/q60/q80 weighted inner-source edges."""
    score = np.asarray(score, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if score.size == 0 or not np.isfinite(score).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("source score/weight input is invalid")
    interior = weighted_quantile(score, weights, np.array([0.2, 0.4, 0.6, 0.8]))
    return np.r_[-np.inf, interior, np.inf].astype(float)


def _validate_prior(prior_alpha: float, prior_beta: float) -> None:
    if prior_alpha is None or prior_beta is None or not np.isclose(prior_alpha, HISTOGRAM_PRIOR_ALPHA) or not np.isclose(prior_beta, HISTOGRAM_PRIOR_BETA):
        raise HistogramPriorError("protocol v1.0.1 freezes Beta(alpha=1,beta=1); alternative priors are not permitted")


def fit_histogram(
    score: np.ndarray,
    correctness: np.ndarray,
    donor: np.ndarray,
    edges: np.ndarray,
    prior_alpha: float = HISTOGRAM_PRIOR_ALPHA,
    prior_beta: float = HISTOGRAM_PRIOR_BETA,
    domain: str = "unknown",
) -> HistogramCorrectnessEstimator:
    """Fit one domain's donor-aware histogram using frozen protocol v1.0.1."""
    _validate_prior(prior_alpha, prior_beta)
    score = np.asarray(score, dtype=float)
    correctness = np.asarray(correctness, dtype=int)
    donor = np.asarray(donor, dtype=str)
    if not (len(score) == len(correctness) == len(donor)) or len(score) == 0:
        raise ValueError("score/correctness/donor arrays must be nonempty and aligned")
    if not np.isin(correctness, [0, 1]).all():
        raise ValueError("correctness must be binary")
    bin_index = histogram_bin_index(score, edges)
    donor_rows: list[dict[str, object]] = []
    for index in range(BIN_COUNT):
        mask = bin_index == index
        if not mask.any():
            continue
        frame = pd.DataFrame({"donor": donor[mask], "correctness": correctness[mask], "bin": index})
        grouped = frame.groupby(["donor", "bin"], sort=True, observed=True).correctness.agg(correct_count="sum", cell_count="size").reset_index()
        grouped["posterior_estimate"] = (grouped.correct_count + HISTOGRAM_PRIOR_ALPHA) / (grouped.cell_count + HISTOGRAM_PRIOR_ALPHA + HISTOGRAM_PRIOR_BETA)
        grouped["domain"] = domain
        donor_rows.extend(grouped.to_dict("records"))
    donor_summary = pd.DataFrame.from_records(donor_rows, columns=["domain", "donor", "bin", "correct_count", "cell_count", "posterior_estimate"])
    summary_rows: list[dict[str, object]] = []
    probabilities = np.full(BIN_COUNT, np.nan, dtype=float)
    donor_counts = np.zeros(BIN_COUNT, dtype=np.int64)
    cell_counts = np.zeros(BIN_COUNT, dtype=np.int64)
    correct_counts = np.zeros(BIN_COUNT, dtype=np.int64)
    estimable = np.zeros(BIN_COUNT, dtype=bool)
    for index in range(BIN_COUNT):
        donor_bin = donor_summary.loc[donor_summary.bin.eq(index)]
        donor_count = len(donor_bin)
        cells = int(donor_bin.cell_count.sum())
        correct = int(donor_bin.correct_count.sum())
        posterior = float(donor_bin.posterior_estimate.mean()) if donor_count else float("nan")
        is_estimable = donor_count > 0
        probabilities[index] = posterior
        donor_counts[index], cell_counts[index], correct_counts[index], estimable[index] = donor_count, cells, correct, is_estimable
        summary_rows.append({
            "domain": domain, "bin": index, "left_edge": float(edges[index]), "right_edge": float(edges[index + 1]),
            "donor_count": donor_count, "cell_count": cells, "correct_count": correct,
            "posterior_estimate": posterior, "estimable": is_estimable,
            "prior_alpha": HISTOGRAM_PRIOR_ALPHA, "prior_beta": HISTOGRAM_PRIOR_BETA,
            "aggregation": "donor_equal_mean_of_donor_posterior_means",
        })
    bin_summary = pd.DataFrame.from_records(summary_rows)
    return HistogramCorrectnessEstimator(
        domain=domain, edges=np.asarray(edges, dtype=float), probabilities=probabilities,
        donor_counts=donor_counts, cell_counts=cell_counts, correct_counts=correct_counts,
        estimable=estimable, prior_alpha=HISTOGRAM_PRIOR_ALPHA, prior_beta=HISTOGRAM_PRIOR_BETA,
        donor_bin_summary=donor_summary, bin_summary=bin_summary,
    )
