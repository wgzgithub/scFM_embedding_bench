"""Validation and normalization for public cell-level prediction tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "scenario_id",
    "method_id",
    "cell_id",
    "donor_id",
    "role",
    "confidence",
}
ALLOWED_ROLES = {
    "source_mapping",
    "source_evaluation",
    "target_development",
    "target_evaluation",
}
REQUIRED_ANALYSIS_ROLES = {
    "source_mapping",
    "target_development",
    "target_evaluation",
}


class PredictionValidationError(ValueError):
    """Raised when a public prediction table violates the frozen contract."""


@dataclass(frozen=True)
class ValidatedPredictions:
    """Normalized prediction table plus its machine-readable validation."""

    frame: pd.DataFrame
    report: dict[str, Any]


def load_prediction_table(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load CSV/Parquet input or copy an in-memory frame."""
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise PredictionValidationError(f"prediction table does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise PredictionValidationError("prediction input must be CSV or Parquet")


def _correctness(frame: pd.DataFrame) -> pd.Series:
    has_correctness = "correctness" in frame.columns
    has_labels = "true_label" in frame.columns
    if has_labels and "predicted_class" not in frame.columns:
        raise PredictionValidationError("true_label requires predicted_class")
    if not has_correctness and not has_labels:
        raise PredictionValidationError(
            "provide correctness or both true_label and predicted_class"
        )
    derived = (
        frame["true_label"].astype(str).eq(frame["predicted_class"].astype(str)).astype(int)
        if has_labels
        else None
    )
    if has_correctness:
        numeric = pd.to_numeric(frame["correctness"], errors="raise")
        if not numeric.isin([0, 1]).all():
            raise PredictionValidationError("correctness must contain only 0 or 1")
        supplied = numeric.astype(int)
        if derived is not None and not supplied.equals(derived):
            raise PredictionValidationError(
                "supplied correctness conflicts with true_label/predicted_class"
            )
        return supplied
    assert derived is not None
    return derived


def _normalize_weights(frame: pd.DataFrame, weighting: str) -> tuple[pd.Series, str]:
    keys = ["scenario_id", "method_id", "role"]
    if weighting == "provided" and "analysis_weight" not in frame.columns:
        raise PredictionValidationError(
            "the protocol requires provided weights but analysis_weight is missing"
        )
    if "analysis_weight" in frame.columns and weighting != "donor_equal":
        weight = pd.to_numeric(frame["analysis_weight"], errors="raise").astype(float)
        if not np.isfinite(weight).all() or not weight.gt(0).all():
            raise PredictionValidationError(
                "analysis_weight must be finite and strictly positive"
            )
        denominator = weight.groupby([frame[key] for key in keys], sort=False).transform("sum")
        return weight / denominator, "provided_normalized_within_role"

    donor_cells = frame.groupby(
        keys + ["donor_id"], sort=False, observed=True
    )["cell_id"].transform("size")
    donor_count = frame.groupby(keys, sort=False, observed=True)["donor_id"].transform(
        "nunique"
    )
    return 1.0 / donor_count.astype(float) / donor_cells.astype(float), "donor_equal"


def validate_prediction_table(
    source: str | Path | pd.DataFrame,
    *,
    minimum_target_evaluation_donors: int = 2,
    weighting: str = "auto",
) -> ValidatedPredictions:
    """Validate, normalize and donor-weight a public prediction table.

    ``weighting`` is ``auto`` (use ``analysis_weight`` when present), ``donor_equal``
    or ``provided``.
    """
    frame = load_prediction_table(source)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise PredictionValidationError(f"missing required columns: {sorted(missing)}")
    if frame.empty:
        raise PredictionValidationError("prediction table is empty")

    result = frame.copy()
    string_columns = [
        "scenario_id",
        "method_id",
        "cell_id",
        "donor_id",
        "role",
    ]
    if "predicted_class" in result.columns:
        string_columns.append("predicted_class")
    for column in string_columns:
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise PredictionValidationError(f"{column} contains missing/empty values")
        result[column] = result[column].astype(str)

    unknown_roles = sorted(set(result["role"]) - ALLOWED_ROLES)
    if unknown_roles:
        raise PredictionValidationError(f"unsupported roles: {unknown_roles}")
    confidence = pd.to_numeric(result["confidence"], errors="raise").astype(float)
    if not np.isfinite(confidence).all() or not confidence.between(0.0, 1.0).all():
        raise PredictionValidationError("confidence must be finite and within [0, 1]")
    result["confidence"] = confidence
    result["correctness"] = _correctness(result)

    key = ["scenario_id", "method_id", "cell_id"]
    if result.duplicated(key).any():
        raise PredictionValidationError(
            "scenario_id × method_id × cell_id must be unique"
        )

    pair_reports: list[dict[str, Any]] = []
    for (scenario, method), pair in result.groupby(
        ["scenario_id", "method_id"], sort=True, observed=True
    ):
        roles = set(pair["role"])
        missing_roles = REQUIRED_ANALYSIS_ROLES - roles
        if missing_roles:
            raise PredictionValidationError(
                f"{scenario}/{method} missing roles: {sorted(missing_roles)}"
            )
        development = set(
            pair.loc[pair["role"].eq("target_development"), "donor_id"]
        )
        evaluation = set(
            pair.loc[pair["role"].eq("target_evaluation"), "donor_id"]
        )
        overlap = development & evaluation
        if overlap:
            raise PredictionValidationError(
                f"target development/evaluation donor leakage in {scenario}/{method}: "
                f"{sorted(overlap)[:5]}"
            )
        if len(evaluation) < int(minimum_target_evaluation_donors):
            raise PredictionValidationError(
                f"{scenario}/{method} has fewer than "
                f"{minimum_target_evaluation_donors} target evaluation donors"
            )
        pair_reports.append(
            {
                "scenario_id": scenario,
                "method_id": method,
                "rows": int(len(pair)),
                "source_mapping_donors": int(
                    pair.loc[pair.role.eq("source_mapping"), "donor_id"].nunique()
                ),
                "target_development_donors": int(len(development)),
                "target_evaluation_donors": int(len(evaluation)),
                "development_evaluation_overlap": 0,
            }
        )

    result["analysis_weight"], weighting_used = _normalize_weights(result, weighting)
    sums = result.groupby(
        ["scenario_id", "method_id", "role"], observed=True
    )["analysis_weight"].sum()
    if not np.allclose(sums.to_numpy(float), 1.0, atol=1e-12, rtol=0):
        raise PredictionValidationError("analysis weights do not sum to one within role")

    report = {
        "status": "PASS",
        "rows": int(len(result)),
        "scenarios": int(result["scenario_id"].nunique()),
        "methods": int(result["method_id"].nunique()),
        "pairs": int(result.groupby(["scenario_id", "method_id"]).ngroups),
        "weighting": weighting_used,
        "predicted_class_available": "predicted_class" in result.columns,
        "cell_bootstrap_used": False,
        "target_evaluation_labels_used_for_fit": False,
        "pairs_detail": pair_reports,
    }
    return ValidatedPredictions(result, report)
