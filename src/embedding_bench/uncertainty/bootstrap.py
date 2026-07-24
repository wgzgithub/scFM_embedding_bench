"""Paired donor resampling, never a cell bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd


class BootstrapUnitError(ValueError):
    """Raised when an unsupported bootstrap unit is requested."""


def paired_donor_bootstrap(records: pd.DataFrame, endpoint_function, replicates: int, seed: int, unit: str = "donor") -> pd.DataFrame:
    if unit != "donor":
        raise BootstrapUnitError("cell bootstrap is prohibited; unit must be donor")
    donors = np.array(sorted(records.donor.unique()))
    rng = np.random.default_rng(seed)
    output: list[dict[str, object]] = []
    for replicate in range(replicates):
        draw = rng.choice(donors, size=len(donors), replace=True)
        multiplicity = pd.Series(draw).value_counts().to_dict()
        pieces = []
        for donor, count in multiplicity.items():
            piece = records.loc[records.donor.eq(donor)].copy()
            piece["bootstrap_multiplicity"] = count
            piece["bootstrap_weight"] = piece["primary_weight"] * count
            pieces.append(piece)
        drawn = pd.concat(pieces, ignore_index=True)
        values = endpoint_function(drawn, "bootstrap_weight")
        for endpoint, value in values.items():
            output.append({"replicate": replicate, "endpoint": endpoint, "value": float(value), "finite": bool(np.isfinite(value)), "sampled_donors": ";".join(draw.tolist())})
    return pd.DataFrame.from_records(output)
