"""Tabular output schemas for synthetic statistical artifacts."""

from __future__ import annotations

import pandas as pd


REQUIRED_OOF_COLUMNS = {"synthetic_world", "cell_id", "donor", "tissue", "label", "predicted_label", "correctness", "msp", "margin", "primary_weight", "standardized_weight", "outer_fold", "inner_lineage", "probe_config_id", "score_creation_version"}
REQUIRED_ENDPOINT_COLUMNS = {"synthetic_world", "model_placeholder", "score", "tissue", "weighting_scheme", "estimator", "endpoint", "point_estimate", "donor_count", "cell_count", "fold", "analysis_role"}


def validate_output_frame(frame: pd.DataFrame, kind: str) -> None:
    required = REQUIRED_OOF_COLUMNS if kind == "oof_predictions" else REQUIRED_ENDPOINT_COLUMNS if kind == "endpoints" else set()
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{kind} lacks required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{kind} is empty")
