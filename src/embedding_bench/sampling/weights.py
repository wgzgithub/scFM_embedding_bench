"""Protocol-fixed donor-equal primary and type-standardized weights."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_analysis_weights(sampled: pd.DataFrame, frozen_classes: tuple[str, ...]) -> pd.DataFrame:
    required = {"donor", "tissue", "label", "inclusion_probability"}
    missing = required - set(sampled.columns)
    if missing:
        raise ValueError(f"sampled records missing: {sorted(missing)}")
    result = sampled.copy()
    result["inverse_inclusion"] = 1.0 / result["inclusion_probability"].astype(float)
    donor_count = result.donor.nunique()
    denominator = result.groupby(["donor", "tissue"], observed=True)["inverse_inclusion"].transform("sum")
    result["primary_weight"] = result.inverse_inclusion / denominator / donor_count
    counts = result.groupby(["donor", "tissue", "label"], observed=True).label.transform("size")
    result["standardized_weight"] = 1.0 / donor_count / len(frozen_classes) / counts
    return result


def validate_weight_sums(records: pd.DataFrame, tolerance: float = 1e-10) -> dict[str, float]:
    donor_count = records.donor.nunique()
    primary_by_donor = records.groupby(["donor", "tissue"], observed=True).primary_weight.sum()
    standardized_by_donor = records.groupby(["donor", "tissue"], observed=True).standardized_weight.sum()
    if not np.allclose(primary_by_donor.to_numpy(), 1.0 / donor_count, atol=tolerance):
        raise ValueError("primary donor/tissue weights do not sum to 1/N donors")
    if not np.allclose(standardized_by_donor.to_numpy(), 1.0 / donor_count, atol=tolerance):
        raise ValueError("standardized donor/tissue weights do not sum to 1/N donors")
    tissue_sums = records.groupby("tissue", observed=True).primary_weight.sum()
    standard_tissue_sums = records.groupby("tissue", observed=True).standardized_weight.sum()
    if not np.allclose(tissue_sums.to_numpy(), 1.0, atol=tolerance):
        raise ValueError("primary tissue weights do not sum to one")
    if not np.allclose(standard_tissue_sums.to_numpy(), 1.0, atol=tolerance):
        raise ValueError("standardized tissue weights do not sum to one")
    return {
        "primary_max_donor_tissue_error": float(np.max(np.abs(primary_by_donor - 1.0 / donor_count))),
        "standardized_max_donor_tissue_error": float(np.max(np.abs(standardized_by_donor - 1.0 / donor_count))),
        "primary_max_tissue_error": float(np.max(np.abs(tissue_sums - 1.0))),
        "standardized_max_tissue_error": float(np.max(np.abs(standard_tissue_sums - 1.0))),
    }
