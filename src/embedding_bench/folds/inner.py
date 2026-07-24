"""Deterministic three-way donor inner folds."""

from __future__ import annotations

import hashlib

import pandas as pd


def _rank(seed: int, donor: str) -> str:
    return hashlib.sha256(f"{seed}|{donor}".encode()).hexdigest()


def make_inner_folds(train_donors: list[str], chemistries: dict[str, str], outer_fold: int, seed: int) -> pd.DataFrame:
    """Round-robin within chemistry so available strata are distributed."""
    rows: list[dict[str, object]] = []
    assignment: dict[str, int] = {}
    for chemistry in sorted(set(chemistries[donor] for donor in train_donors)):
        members = sorted((d for d in train_donors if chemistries[d] == chemistry), key=lambda d: _rank(seed + outer_fold, d))
        for index, donor in enumerate(members):
            assignment[donor] = index % 3 + 1
    for donor in sorted(train_donors):
        for tissue in ("source", "target"):
            rows.append({"donor": donor, "tissue": tissue, "outer_fold": outer_fold,
                         "inner_fold": assignment[donor], "chemistry": chemistries[donor],
                         "inner_seed": seed + outer_fold})
    return pd.DataFrame.from_records(rows)
