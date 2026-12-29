"""Stable public functions for prediction-table audits.

Every function follows the ``protocol_version`` of the protocol it receives:
2.0.0 (Platt scaling, the default) or 1.0.0 (the initial spline analysis).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from . import endpoints_v2, pipeline
from .input_schema import ValidatedPredictions, validate_prediction_table
from .protocol import ProtocolError, freeze_protocol, is_spline_protocol
from .recovery import run_finite_donor_recovery as _run_spline_recovery
from .recovery_v2 import run_recovery as _run_platt_recovery


@dataclass(frozen=True)
class AuditResult:
    """Tables of one run. The last two are ``None`` under protocol 1.0.0."""

    status: str
    output_dir: Path
    decomposition: pd.DataFrame
    gate: pd.DataFrame
    recovery_summary: pd.DataFrame
    validation: dict[str, Any]
    matched_acceptance: pd.DataFrame | None = None
    recovery_boundaries: pd.DataFrame | None = None


def validate_predictions(
    predictions: str | Path | pd.DataFrame,
    *,
    minimum_target_evaluation_donors: int = 2,
    weighting: str = "auto",
) -> ValidatedPredictions:
    return validate_prediction_table(
        predictions,
        minimum_target_evaluation_donors=minimum_target_evaluation_donors,
        weighting=weighting,
    )


def decompose_reliability(
    predictions: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Losses, Q, M, residual and gains from a validated prediction frame."""
    if is_spline_protocol(protocol):
        return pipeline.decompose_reliability(predictions, protocol)[0]
    return endpoints_v2.decompose(predictions, protocol)[0]


def apply_material_gap_gate(
    decomposition: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Protocol 1.0.0 gate on ``L0 - L_star``."""
    if not is_spline_protocol(protocol):
        raise ProtocolError("use apply_gain_thresholds with protocol 2.0.0")
    return pipeline.apply_material_gap_gate(decomposition, protocol)


def apply_gain_thresholds(
    decomposition: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Protocol 2.0.0 comparison of each gain with delta."""
    if is_spline_protocol(protocol):
        raise ProtocolError("use apply_material_gap_gate with protocol 1.0.0")
    return endpoints_v2.gain_thresholds(decomposition, protocol)


def compare_matched_acceptance(
    predictions: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Error rate among accepted predictions at equal acceptance fractions."""
    if is_spline_protocol(protocol):
        raise ProtocolError("matched acceptance requires protocol 2.0.0")
    _, combinations = endpoints_v2.decompose(predictions, protocol)
    return endpoints_v2.matched_acceptance(combinations, protocol)


def run_finite_donor_recovery(
    predictions: pd.DataFrame,
    decomposition: pd.DataFrame,
    gate: pd.DataFrame | None,
    protocol: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return replicates, summary, minimum donor counts and fit failures.

    ``gate`` selects the combinations under protocol 1.0.0. Protocol 2.0.0
    selects each mapping by its own gain in ``decomposition`` and ignores it.
    """
    if is_spline_protocol(protocol):
        return _run_spline_recovery(predictions, decomposition, gate, protocol)
    return _run_platt_recovery(predictions, decomposition, protocol)


def run_audit(
    predictions: str | Path | pd.DataFrame,
    protocol: str | Path | Mapping[str, Any] | None,
    output_dir: str | Path,
    *,
    protocol_sha256: str | None = None,
) -> AuditResult:
    """Run a complete audit. ``protocol=None`` uses the packaged default."""
    payload = pipeline.run_pipeline(
        predictions,
        protocol,
        output_dir,
        expected_protocol_sha256=protocol_sha256,
    )
    return AuditResult(**payload)
