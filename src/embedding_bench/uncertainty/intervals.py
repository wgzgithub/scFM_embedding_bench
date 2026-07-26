"""Percentile confidence intervals for precomputed bootstrap endpoints."""

from __future__ import annotations

import numpy as np


def percentile_interval(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    return {"bootstrap_median": float(np.median(finite)) if len(finite) else float("nan"), "ci_lower": float(np.quantile(finite, 0.025)) if len(finite) else float("nan"), "ci_upper": float(np.quantile(finite, 0.975)) if len(finite) else float("nan"), "finite_fraction": float(len(finite) / len(values)) if len(values) else 0.0}
