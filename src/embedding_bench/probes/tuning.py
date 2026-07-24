"""Nested donor-CV selection for the protocol-fixed C grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def donor_equal_type_log_loss(records: pd.DataFrame, probability_columns: list[str], classes: tuple[str, ...]) -> float:
    """Average per-donor, per-class loss so cells do not determine the target."""
    losses: list[float] = []
    for _, group in records.groupby(["donor", "label"], sort=True, observed=True):
        y_index = np.array([classes.index(value) for value in group.label], dtype=int)
        probabilities = group.loc[:, probability_columns].to_numpy(float)
        losses.append(float(log_loss(y_index, probabilities, labels=list(range(len(classes))))) )
    return float(np.mean(losses))


def select_regularization(candidate_losses: dict[float, list[float]]) -> tuple[float, dict[float, float]]:
    means = {float(candidate): float(np.mean(values)) for candidate, values in candidate_losses.items()}
    best = min(means.values())
    selected = min(candidate for candidate, value in means.items() if np.isclose(value, best, atol=1e-12, rtol=0.0))
    return selected, means
