"""Assemble one explicit prediction table per registered method."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from embedding_bench.audit.input_schema import (
    ValidatedPredictions,
    load_prediction_table,
    validate_prediction_table,
)

from embedding_bench.audit.protocol import is_spline_protocol, load_protocol

from .config import StudyConfig, StudyConfigError


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class AssembledStudy:
    validated: ValidatedPredictions
    method_order: tuple[str, ...]
    scenario_order: tuple[str, ...]
    input_manifest: tuple[dict[str, Any], ...]


def assemble_study(config: StudyConfig) -> AssembledStudy:
    """Load each registered method exactly once and validate the joint matrix."""

    if not config.methods:
        raise StudyConfigError(
            "no methods are registered; use `embedding-bench study add-method`"
        )
    frames: list[pd.DataFrame] = []
    records: list[dict[str, Any]] = []
    scenario_first_seen: list[str] = []
    for position, method in enumerate(config.methods):
        frame = load_prediction_table(method.predictions)
        if "method_id" not in frame:
            frame["method_id"] = method.method_id
        observed = set(frame["method_id"].dropna().astype(str))
        if observed != {method.method_id}:
            raise StudyConfigError(
                f"{method.method_id} prediction table contains method_id values "
                f"{sorted(observed)}"
            )
        for scenario in frame["scenario_id"].dropna().astype(str):
            if scenario not in scenario_first_seen:
                scenario_first_seen.append(scenario)
        frames.append(frame)
        records.append(
            {
                "method_id": method.method_id,
                "display_name": method.display_name,
                "kind": method.kind,
                "method_position": position,
                "manifest_path": str(method.manifest_path),
                "manifest_sha256": sha256_file(method.manifest_path),
                "prediction_path": str(method.predictions),
                "prediction_sha256": sha256_file(method.predictions),
                "prediction_bytes": method.predictions.stat().st_size,
                "prediction_rows": int(len(frame)),
            }
        )
    combined = pd.concat(frames, ignore_index=True, sort=False)
    protocol = load_protocol(config.protocol)
    settings = protocol["input"]
    validated = validate_prediction_table(
        combined,
        weighting="auto" if is_spline_protocol(protocol) else settings["weighting"],
        minimum_target_evaluation_donors=settings["minimum_target_evaluation_donors"],
    )
    method_order = tuple(method.method_id for method in config.methods)
    observed_scenarios = set(validated.frame["scenario_id"])
    if config.scenario_order:
        if set(config.scenario_order) != observed_scenarios:
            raise StudyConfigError(
                "analysis.scenario_order must contain every observed scenario exactly once"
            )
        scenario_order = config.scenario_order
    else:
        scenario_order = tuple(scenario_first_seen)
    pair_matrix = (
        validated.frame[["scenario_id", "method_id"]]
        .drop_duplicates()
        .assign(present=1)
        .pivot(index="method_id", columns="scenario_id", values="present")
        .reindex(index=method_order, columns=scenario_order)
    )
    missing = [
        f"{method}/{scenario}"
        for method in method_order
        for scenario in scenario_order
        if pd.isna(pair_matrix.loc[method, scenario])
    ]
    if config.require_complete_matrix and missing:
        raise StudyConfigError(
            "incomplete method-scenario matrix; missing pairs: "
            + ", ".join(missing[:20])
        )
    return AssembledStudy(
        validated=validated,
        method_order=method_order,
        scenario_order=scenario_order,
        input_manifest=tuple(records),
    )
