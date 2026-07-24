"""Hard invariants for outer/inner donor partitions."""

from __future__ import annotations

import pandas as pd


def validate_fold_manifest(manifest: pd.DataFrame, outer_manifest: pd.DataFrame | None = None) -> dict[str, object]:
    """Validate inner partitions against their separate frozen outer map."""
    outer = (outer_manifest if outer_manifest is not None else manifest).loc[:, ["donor", "tissue", "outer_fold"]].drop_duplicates()
    if outer.groupby("donor").outer_fold.nunique().ne(1).any():
        raise ValueError("a donor has different outer folds across tissues")
    counts = outer.drop_duplicates("donor").outer_fold.value_counts().sort_index().to_dict()
    if counts != {1: 5, 2: 5, 3: 5, 4: 4}:
        raise ValueError(f"outer folds must be 5/5/5/4, got {counts}")
    for fold in range(1, 5):
        records = manifest.loc[manifest.outer_fold.eq(fold)]
        inner_donors = records.donor.unique()
        if len(inner_donors) < 14:
            raise ValueError("inner manifest lacks outer train donors")
        if records.groupby("donor").inner_fold.nunique().ne(1).any():
            raise ValueError("a donor differs across tissues in inner fold")
        if not set(records.inner_fold.unique()) <= {1, 2, 3}:
            raise ValueError("invalid inner fold")
    return {"outer_fold_sizes": counts, "outer_donors": int(outer.donor.nunique())}
