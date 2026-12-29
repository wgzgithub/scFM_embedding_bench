"""Public prediction-table reliability audit API."""

from .api import (
    AuditResult,
    apply_gain_thresholds,
    apply_material_gap_gate,
    compare_matched_acceptance,
    decompose_reliability,
    freeze_protocol,
    run_audit,
    run_finite_donor_recovery,
    validate_predictions,
)

__all__ = [
    "AuditResult",
    "apply_gain_thresholds",
    "apply_material_gap_gate",
    "compare_matched_acceptance",
    "decompose_reliability",
    "freeze_protocol",
    "run_audit",
    "run_finite_donor_recovery",
    "validate_predictions",
]
