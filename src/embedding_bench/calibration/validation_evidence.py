"""Frozen evidence and stable-boundary rules shared by mapping audits."""

from __future__ import annotations

from typing import Any

import pandas as pd


EVIDENCE_LEVELS = (
    "ROBUST_POSITIVE",
    "SUGGESTIVE_POSITIVE",
    "NO_STABLE_EVIDENCE",
    "ROBUST_HARM",
)


def evidence_class(median: float, q025: float, q975: float) -> str:
    if q025 > 0:
        return "ROBUST_POSITIVE"
    if q975 < 0:
        return "ROBUST_HARM"
    if median > 0:
        return "SUGGESTIVE_POSITIVE"
    return "NO_STABLE_EVIDENCE"


def stable_boundary_record(summary: pd.DataFrame) -> dict[str, Any]:
    """Apply the frozen ROBUST_POSITIVE + RF25 + P(improve)>=.80 rule."""
    ordered = summary.sort_values("budget", kind="mergesort").copy()
    reached = (
        ordered.q025_absolute_improvement.gt(0)
        & ordered.median_recovery_fraction.ge(0.25)
        & ordered.p_better_than_L0.ge(0.80)
    )
    minimum: int | str = (
        int(ordered.loc[reached, "budget"].iloc[0])
        if reached.any() else "NOT_REACHED_WITHIN_AVAILABLE_RANDOM_RESERVE"
    )
    sustained: int | str = "NOT_REACHED_WITHIN_AVAILABLE_RANDOM_RESERVE"
    for row in ordered.itertuples(index=False):
        tail = ordered.loc[ordered.budget.ge(int(row.budget))]
        tail_reached = (
            tail.q025_absolute_improvement.gt(0)
            & tail.median_recovery_fraction.ge(0.25)
            & tail.p_better_than_L0.ge(0.80)
        )
        if bool(tail_reached.all()):
            sustained = int(row.budget)
            break
    return {
        "minimum_boundary_budget": minimum,
        "minimum_sustained_boundary_budget": sustained,
        "status": "BOUNDARY_REACHED" if reached.any() else "NOT_REACHED_WITHIN_AVAILABLE_RANDOM_RESERVE",
    }
