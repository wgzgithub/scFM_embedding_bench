"""Donor-aware endpoint table helpers."""

from __future__ import annotations

import pandas as pd


def endpoint_rows(world: str, tissue: str, score: str, weighting: str, estimator: str, endpoints: dict[str, float], donor_count: int, cell_count: int, role: str = "primary", fold: int | str = "pooled") -> list[dict[str, object]]:
    return [{"synthetic_world": world, "model_placeholder": "synthetic", "score": score, "tissue": tissue, "weighting_scheme": weighting, "estimator": estimator, "endpoint": name, "point_estimate": value, "donor_count": donor_count, "cell_count": cell_count, "fold": fold, "analysis_role": role} for name, value in endpoints.items()]


def as_endpoint_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows)
