"""Frozen-like 5/5/5/4 outer donor assignments for synthetic donors."""

from __future__ import annotations

import pandas as pd


def make_outer_folds(donors: list[str], chemistries: dict[str, str], seed: int) -> pd.DataFrame:
    if len(donors) != 19:
        raise ValueError("formal synthetic integration requires exactly 19 donors")
    sizes = (5, 5, 5, 4)
    rows: list[dict[str, object]] = []
    offset = 0
    for fold, size in enumerate(sizes, start=1):
        for donor in donors[offset:offset + size]:
            for tissue in ("source", "target"):
                rows.append({"donor": donor, "tissue": tissue, "outer_fold": fold,
                             "chemistry": chemistries[donor], "outer_seed": seed})
        offset += size
    return pd.DataFrame.from_records(rows)


def outer_train_test(folds: pd.DataFrame, outer_fold: int) -> tuple[list[str], list[str]]:
    donor_fold = folds.loc[:, ["donor", "outer_fold"]].drop_duplicates()
    heldout = sorted(donor_fold.loc[donor_fold.outer_fold.eq(outer_fold), "donor"])
    train = sorted(donor_fold.loc[~donor_fold.outer_fold.eq(outer_fold), "donor"])
    if set(train) & set(heldout):
        raise ValueError("outer train/test donors overlap")
    return train, heldout
