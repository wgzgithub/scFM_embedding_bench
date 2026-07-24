"""Raw probability-score construction; calibration never changes these values."""

from __future__ import annotations

import numpy as np
import pandas as pd


def probabilities_to_predictions(records: pd.DataFrame, classes: tuple[str, ...]) -> pd.DataFrame:
    result = records.copy()
    columns = [f"probability_{index}" for index in range(len(classes))]
    probabilities = result.loc[:, columns].to_numpy(dtype=float)
    if (probabilities < -1e-12).any() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("multinomial probabilities must be nonnegative and sum to one")
    order = np.argsort(probabilities, axis=1)
    top = order[:, -1]
    result["predicted_label"] = [classes[index] for index in top]
    result["correctness"] = (result.predicted_label == result.label).astype(int)
    result["msp"] = probabilities[np.arange(len(result)), top]
    result["margin"] = probabilities[np.arange(len(result)), order[:, -1]] - probabilities[np.arange(len(result)), order[:, -2]]
    return result
