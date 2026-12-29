"""Selective risk at matched acceptance.

A score ranks cells; the top fraction `c` of the weight is accepted. Tied scores are accepted
in proportion, which is the expected value under random tie-breaking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScoreOrder:
    """Score-dependent part of the risk–coverage curve; weights can change (bootstrap)."""

    order: np.ndarray  # cells sorted by decreasing score
    ends: np.ndarray  # last sorted position of each tie group
    n_tied_cells: int  # cells that share their score with another cell


def score_order(score: np.ndarray) -> ScoreOrder:
    s = np.asarray(score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ss = s[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    sizes = np.diff(np.r_[-1, ends])
    return ScoreOrder(order, ends, int(sizes[sizes > 1].sum()))


def curve(so: ScoreOrder, error: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative (coverage, error mass) at tie-group ends, both as shares of total weight, with a (0, 0) start."""
    w = weight[so.order]
    tot = w.sum()
    cw = np.cumsum(w)[so.ends] / tot
    ce = np.cumsum(w * error[so.order])[so.ends] / tot
    return np.r_[0.0, cw], np.r_[0.0, ce]


def risk_at_coverage(so: ScoreOrder, error: np.ndarray, weight: np.ndarray, coverages: np.ndarray) -> np.ndarray:
    cw, ce = curve(so, error, weight)
    c = np.asarray(coverages, dtype=np.float64)
    return np.interp(c, cw, ce) / c


def aurc(so: ScoreOrder, error: np.ndarray, weight: np.ndarray) -> float:
    """Tie-grouped right-endpoint step integral (the frozen convention of `estimands.rank`)."""
    cw, ce = curve(so, error, weight)
    keep = cw[1:] > 0
    return float(np.sum(np.diff(cw)[keep] * (ce[1:][keep] / cw[1:][keep])))
