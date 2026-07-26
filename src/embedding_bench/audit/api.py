"""Stable public functions for EmbeddingBench v0.1.x."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .input_schema import ValidatedPredictions, validate_prediction_table
from .pipeline import (
    apply_material_gap_gate as _apply_material_gap_gate,
    decompose_reliability as _decompose_reliability,
    run_pipeline,
)
from .protocol import freeze_protocol
from .recovery import run_finite_donor_recovery as _run_finite_donor_recovery


@dataclass(frozen=True)
class AuditResult:
    status: str
    output_dir: Path
    decomposition: pd.DataFrame
    gate: pd.DataFrame
    recovery_summary: pd.DataFrame
    validation: dict[str, Any]


def validate_predictions(
    predictions: str | Path | pd.DataFrame,
    *,
    minimum_target_evaluation_donors: int = 2,
) -> ValidatedPredictions:
    return validate_prediction_table(
        predictions,
        minimum_target_evaluation_donors=minimum_target_evaluation_donors,
    )


def decompose_reliability(
    predictions: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    table, _ = _decompose_reliability(predictions, protocol)
    return table


def apply_material_gap_gate(
    decomposition: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    return _apply_material_gap_gate(decomposition, protocol)


def run_finite_donor_recovery(
    predictions: pd.DataFrame,
    decomposition: pd.DataFrame,
    gate: pd.DataFrame,
    protocol: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return _run_finite_donor_recovery(
        predictions, decomposition, gate, protocol
    )


def run_audit(
    predictions: str | Path | pd.DataFrame,
    protocol: str | Path | Mapping[str, Any] | None,
    output_dir: str | Path,
    *,
    protocol_sha256: str | None = None,
) -> AuditResult:
    payload = run_pipeline(
        predictions,
        protocol,
        output_dir,
        expected_protocol_sha256=protocol_sha256,
    )
    return AuditResult(**payload)
