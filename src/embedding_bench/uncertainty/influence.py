"""Leave-one-donor-out diagnostic recomputation without retraining objects."""

from __future__ import annotations

import pandas as pd


def leave_one_donor_out(records: pd.DataFrame, endpoint_function) -> pd.DataFrame:
    full = endpoint_function(records, "primary_weight")
    rows: list[dict[str, object]] = []
    for donor in sorted(records.donor.unique()):
        observed = endpoint_function(records.loc[~records.donor.eq(donor)], "primary_weight")
        for endpoint, full_value in full.items():
            without = observed[endpoint]
            rows.append({"donor": donor, "endpoint": endpoint, "full_estimate": full_value, "without_donor_estimate": without, "absolute_change": abs(without - full_value), "sign_changed": bool((full_value > 0) != (without > 0)) if full_value != 0 and without != 0 else False})
    return pd.DataFrame.from_records(rows)
