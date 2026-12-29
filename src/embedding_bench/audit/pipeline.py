"""End-to-end prediction-table reliability audit.

``run_pipeline`` freezes the protocol, validates the input, runs the analysis of
the protocol version and writes checksummed outputs. The spline functions in this
module implement protocol 1.0.0; protocol 2.0.0 lives in ``endpoints_v2`` and
``recovery_v2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from embedding_bench import __version__
from embedding_bench.audit.input_schema import (
    ValidatedPredictions,
    validate_prediction_table,
)
from embedding_bench.audit import endpoints_v2
from embedding_bench.audit.outputs import sha256_file, write_json
from embedding_bench.audit.protocol import (
    is_spline_protocol,
    load_protocol,
    protocol_bytes,
    verify_protocol_hash,
)
from embedding_bench.audit.recovery import run_finite_donor_recovery
from embedding_bench.audit.recovery_v2 import run_recovery
from embedding_bench.calibration.correctness_spline import fit_spline
from embedding_bench.estimands.brier import weighted_brier
from embedding_bench.estimands.decomposition import qm_decomposition
from embedding_bench.uncertainty.bootstrap import paired_donor_bootstrap


@dataclass(frozen=True)
class PairContext:
    scenario_id: str
    method_id: str
    evaluation: pd.DataFrame


def _dependency_lock_digest() -> str:
    resource = files("embedding_bench.audit.protocols").joinpath(
        "reference_environment_v0.2.0.lock.txt"
    )
    return hashlib.sha256(resource.read_bytes()).hexdigest()


def _fit_primary_spline(frame: pd.DataFrame):
    mapping = fit_spline(
        frame.confidence.to_numpy(float),
        frame.correctness.to_numpy(int),
        frame.analysis_weight.to_numpy(float),
    )
    if not mapping.converged:
        raise ValueError("primary spline did not converge")
    return mapping


def decompose_reliability(
    predictions: pd.DataFrame,
    protocol: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[PairContext]]:
    records: list[dict[str, Any]] = []
    contexts: list[PairContext] = []
    for (scenario, method), pair in predictions.groupby(
        ["scenario_id", "method_id"], sort=True, observed=True
    ):
        source = pair.loc[pair.role.eq("source_mapping")]
        development = pair.loc[pair.role.eq("target_development")]
        evaluation = pair.loc[pair.role.eq("target_evaluation")].copy()
        source_mapping = _fit_primary_spline(source)
        target_reference = _fit_primary_spline(development)
        source_probability = source_mapping.predict(
            evaluation.confidence.to_numpy(float)
        )
        target_probability = target_reference.predict(
            evaluation.confidence.to_numpy(float)
        )
        correctness = evaluation.correctness.to_numpy(float)
        weights = evaluation.analysis_weight.to_numpy(float)
        l0 = weighted_brier(correctness, source_probability, weights)
        lstar = weighted_brier(correctness, target_probability, weights)
        qm = qm_decomposition(
            correctness, target_probability, source_probability, weights
        )
        material_gap = l0 - lstar
        identity_error = abs(l0 - float(qm["Q_B"]) - float(qm["M_A_to_B"]) - float(qm["R_decomp"]))
        records.append(
            {
                "scenario_id": str(scenario),
                "method_id": str(method),
                "source_mapping_estimator": "PRIMARY_SPLINE",
                "target_reference_estimator": "PRIMARY_SPLINE",
                "source_mapping_donors": int(source.donor_id.nunique()),
                "target_development_donors": int(development.donor_id.nunique()),
                "target_evaluation_donors": int(evaluation.donor_id.nunique()),
                "target_evaluation_cells": int(len(evaluation)),
                "L0": l0,
                "L_star": lstar,
                "Q": float(qm["Q_B"]),
                "M": float(qm["M_A_to_B"]),
                "R_decomp": float(qm["R_decomp"]),
                "decomposition_identity_error": identity_error,
                "material_gap": material_gap,
            }
        )
        evaluation["source_probability"] = source_probability
        evaluation["target_reference_probability"] = target_probability
        contexts.append(PairContext(str(scenario), str(method), evaluation))
    return pd.DataFrame.from_records(records), contexts


def apply_material_gap_gate(
    decomposition: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    delta = float(protocol["material_gap"]["delta"])
    gate = decomposition[
        ["scenario_id", "method_id", "L0", "L_star", "material_gap"]
    ].copy()
    gate["delta"] = delta
    gate["gate_rule"] = "material_gap_strictly_greater_than_delta"
    gate["gate_status"] = np.where(
        gate.material_gap.gt(delta),
        "MATERIAL_HEADROOM_POSITIVE",
        "NO_MATERIAL_GAP_TO_RECOVER",
    )
    return gate


def bootstrap_decomposition(
    contexts: list[PairContext], protocol: Mapping[str, Any]
) -> pd.DataFrame:
    replicates = int(protocol["uncertainty"]["bootstrap_replicates"])
    seed = int(protocol["uncertainty"]["seed"])
    rows: list[dict[str, Any]] = []
    for context in contexts:
        frame = context.evaluation.rename(
            columns={"donor_id": "donor", "analysis_weight": "primary_weight"}
        ).copy()

        def endpoint(sample: pd.DataFrame, weight_column: str) -> dict[str, float]:
            correctness = sample.correctness.to_numpy(float)
            source_probability = sample.source_probability.to_numpy(float)
            target_probability = sample.target_reference_probability.to_numpy(float)
            weights = sample[weight_column].to_numpy(float)
            l0 = weighted_brier(correctness, source_probability, weights)
            lstar = weighted_brier(correctness, target_probability, weights)
            qm = qm_decomposition(
                correctness, target_probability, source_probability, weights
            )
            return {
                "L0": l0,
                "L_star": lstar,
                "Q": float(qm["Q_B"]),
                "M": float(qm["M_A_to_B"]),
                "R_decomp": float(qm["R_decomp"]),
                "material_gap": l0 - lstar,
            }

        raw = paired_donor_bootstrap(
            frame,
            endpoint,
            replicates=replicates,
            seed=seed,
            unit="donor",
        )
        for endpoint_name, values in raw.groupby("endpoint", sort=True):
            finite = values.loc[values.finite, "value"].to_numpy(float)
            rows.append(
                {
                    "scenario_id": context.scenario_id,
                    "method_id": context.method_id,
                    "endpoint": endpoint_name,
                    "replicates_expected": replicates,
                    "replicates_finite": int(len(finite)),
                    "median": float(np.median(finite)) if len(finite) else np.nan,
                    "q025": float(np.quantile(finite, 0.025))
                    if len(finite)
                    else np.nan,
                    "q975": float(np.quantile(finite, 0.975))
                    if len(finite)
                    else np.nan,
                }
            )
    return pd.DataFrame.from_records(rows)


def _input_identity(source: str | Path | pd.DataFrame, frame: pd.DataFrame) -> dict[str, Any]:
    if isinstance(source, pd.DataFrame):
        digest = hashlib.sha256(
            pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
        ).hexdigest()
        return {
            "path": "IN_MEMORY_DATAFRAME",
            "size_bytes": None,
            "sha256": digest,
            "rows": int(len(frame)),
        }
    path = Path(source).expanduser().resolve()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": int(len(frame)),
    }


@dataclass(frozen=True)
class Analysis:
    """What one protocol version contributes to a run directory."""

    tables: dict[str, pd.DataFrame]
    status: str
    validation: dict[str, Any]
    requested_fits: int
    report: list[str]
    result: dict[str, Any]


def _analyze_spline(frame: pd.DataFrame, protocol: Mapping[str, Any]) -> Analysis:
    """Protocol 1.0.0: spline mappings and recovery relative to ``L0``."""
    decomposition, contexts = decompose_reliability(frame, protocol)
    gate = apply_material_gap_gate(decomposition, protocol)
    bootstrap = bootstrap_decomposition(contexts, protocol)
    raw, recovery_summary, boundaries, failures = run_finite_donor_recovery(
        frame, decomposition, gate, protocol
    )
    combined_summary = recovery_summary.merge(
        boundaries,
        on=["scenario_id", "method_id", "estimator_id"],
        how="left",
        validate="many_to_one",
    ) if not recovery_summary.empty else recovery_summary
    positive_pairs = int(
        gate.gate_status.eq("MATERIAL_HEADROOM_POSITIVE").sum()
    )
    readiness = "READY" if positive_pairs else "NO_MATERIAL_GAP_TO_RECOVER"
    return Analysis(
        tables={
            "decomposition.csv": decomposition,
            "material_gap_gate.csv": gate,
            "finite_donor_recovery.parquet": raw,
            "recovery_summary.csv": combined_summary,
            "fit_failure_registry.csv": failures,
            "bootstrap_summary.csv": bootstrap,
        },
        status="PASS",
        validation={
            "pairs": int(len(decomposition)),
            "material_headroom_positive_pairs": positive_pairs,
            "recovery_readiness": readiness,
            "decomposition_identity_max_abs_error": float(
                decomposition.decomposition_identity_error.max()
            ),
        },
        requested_fits=int(
            positive_pairs
            * len(protocol["recovery"]["estimators"])
            * len(protocol["recovery"]["donor_budgets"])
            * int(protocol["recovery"]["permutations"])
        ),
        report=[
            f"- Pairs: {len(decomposition)}",
            f"- Material-headroom-positive pairs: {positive_pairs}",
            f"- Recovery status: `{readiness}`",
        ],
        result={
            "decomposition": decomposition,
            "gate": gate,
            "recovery_summary": combined_summary,
        },
    )


def _analyze_platt(frame: pd.DataFrame, protocol: Mapping[str, Any]) -> Analysis:
    """Protocol 2.0.0: global and type-specific recalibration against raw MSP."""
    decomposition, combinations = endpoints_v2.decompose(frame, protocol)
    thresholds = endpoints_v2.gain_thresholds(decomposition, protocol)
    acceptance = endpoints_v2.matched_acceptance(combinations, protocol)
    bootstrap = endpoints_v2.bootstrap_endpoints(combinations, protocol)
    raw, recovery_summary, boundaries, failures = run_recovery(
        frame, decomposition, protocol
    )
    type_status = endpoints_v2.type_specific_status(frame, protocol)
    endpoints = ["L_raw", "L0", "Q", "M", "R_decomp"]
    if type_status == "RUN":
        endpoints.append("Q_CC")
    identity_error = float(decomposition.decomposition_identity_error.max())
    order_preserved = bool(decomposition.global_mapping_preserves_order.all())
    is_platt = protocol["mappings"]["target_estimator"] == "global_platt"
    checks = {
        "endpoints_finite": bool(np.isfinite(decomposition[endpoints]).all(axis=None)),
        "decomposition_identity_holds": identity_error < 1e-12,
        # An unconstrained spline may reverse order; that is reported, not failed.
        "global_platt_preserves_order": order_preserved if is_platt else None,
    }
    counts = {
        name: int(thresholds[f"{name}_above_delta"].sum())
        for name in ("material_gap", "global_gain", "type_specific_gain", "extra_gain")
    }
    global_change = acceptance.loc[
        acceptance.score.eq("global"), "difference_from_raw_msp"
    ].abs().max()
    delta = protocol["gain_threshold"]["delta"]
    return Analysis(
        tables={
            "decomposition.csv": decomposition,
            "gain_thresholds.csv": thresholds,
            "matched_acceptance.csv": acceptance,
            "finite_donor_recovery.parquet": raw,
            "recovery_summary.csv": recovery_summary,
            "recovery_boundaries.csv": boundaries,
            "fit_failure_registry.csv": failures,
            "bootstrap_summary.csv": bootstrap,
        },
        status="FAIL" if False in checks.values() else "PASS",
        validation={
            "combinations": int(len(decomposition)),
            "combinations_above_delta": counts,
            "type_specific_recalibration": type_status,
            "checks": checks,
            "decomposition_identity_max_abs_error": identity_error,
            "global_mapping_preserves_order": order_preserved,
            "global_mapping_max_abs_error_rate_change": float(global_change),
        },
        requested_fits=int(len(raw)),
        report=[
            f"- Combinations: {len(decomposition)}",
            f"- Source mapping: `{protocol['mappings']['source_estimator']}`; "
            f"target mapping: `{protocol['mappings']['target_estimator']}`",
            f"- Type-specific recalibration: `{type_status}`",
            f"- Material gap (L0 - Q) above {delta}: {counts['material_gap']}",
            f"- Global gain (L_raw - Q) above {delta}: {counts['global_gain']}",
            f"- Extra gain by type (Q - Q_CC) above {delta}: {counts['extra_gain']}",
        ],
        result={
            "decomposition": decomposition,
            "gate": thresholds,
            "recovery_summary": recovery_summary,
            "matched_acceptance": acceptance,
            "recovery_boundaries": boundaries,
        },
    )


def run_pipeline(
    predictions: str | Path | pd.DataFrame,
    protocol_source: str | Path | Mapping[str, Any] | None,
    output_dir: str | Path,
    *,
    expected_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_source)
    protocol_digest = verify_protocol_hash(protocol, expected_protocol_sha256)
    spline_protocol = is_spline_protocol(protocol)
    minimum = int(protocol["input"].get("minimum_target_evaluation_donors", 2))
    validated: ValidatedPredictions = validate_prediction_table(
        predictions,
        minimum_target_evaluation_donors=minimum,
        # Protocol 1.0.0 always used analysis_weight when it was present.
        weighting="auto" if spline_protocol else protocol["input"]["weighting"],
    )
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    frozen_at = datetime.now(timezone.utc)
    (output / "resolved_protocol.yaml").write_bytes(protocol_bytes(protocol))
    receipt = {
        "package_version": __version__,
        "protocol_version": str(protocol["protocol_version"]),
        "protocol_sha256": protocol_digest,
        "frozen_at_utc": frozen_at.isoformat(),
        "execution_started": False,
        "metrics_computed_before_freeze": False,
    }
    write_json(output / "protocol_freeze_receipt.json", receipt)
    started = datetime.now(timezone.utc)
    if started <= frozen_at:
        raise RuntimeError("protocol was not frozen before execution")

    input_identity = _input_identity(predictions, validated.frame)
    write_json(output / "resolved_input_manifest.json", input_identity)
    write_json(output / "input_validation.json", validated.report)

    analyze = _analyze_spline if spline_protocol else _analyze_platt
    analysis = analyze(validated.frame, protocol)
    for name, table in analysis.tables.items():
        if name.endswith(".parquet"):
            table.to_parquet(output / name, index=False)
        else:
            table.to_csv(output / name, index=False)
    raw = analysis.tables["finite_donor_recovery.parquet"]

    validation = {
        "status": analysis.status,
        "package_version": __version__,
        "protocol_sha256": protocol_digest,
        "input_validation": "PASS",
        **analysis.validation,
        "target_evaluation_labels_used_for_fit": False,
        "cell_bootstrap_used": False,
        "model_inference_run": False,
        "embedding_run": False,
        "registry_read_or_modified": False,
    }
    write_json(output / "validation.json", validation)

    generated = [
        "resolved_protocol.yaml",
        "protocol_freeze_receipt.json",
        "resolved_input_manifest.json",
        "input_validation.json",
        *analysis.tables,
        "validation.json",
    ]
    output_checksums = {
        name: sha256_file(output / name)
        for name in generated
    }
    manifest = {
        "package_name": "embedding-bench",
        "package_version": __version__,
        "protocol_version": str(protocol["protocol_version"]),
        "protocol_sha256": protocol_digest,
        "input": input_identity,
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "seed": {
            "recovery": int(protocol["recovery"]["seed"]),
            "bootstrap": int(protocol["uncertainty"]["seed"]),
        },
        "requested_fits": analysis.requested_fits,
        "successful_fits": int(raw.fit_status.isin(["PASS", "DEGENERATE_SINGLE_CLASS_FALLBACK"]).sum()),
        "failed_fits": int(raw.fit_status.eq("FIT_FAILED").sum()),
        "dependency_lock_digest": _dependency_lock_digest(),
        "output_checksums": output_checksums,
    }
    write_json(output / "run_manifest.json", manifest)
    report = [
        "# EmbeddingBench reliability audit",
        "",
        f"- Status: **{validation['status']}**",
        *analysis.report,
        f"- Finite-donor fits: {manifest['successful_fits']} successful / "
        f"{manifest['failed_fits']} failed",
        "- Target-evaluation labels used for fitting: false",
        "- Model or embedding inference performed: false",
        "",
        "Material gap and M are reported separately; the empirical decomposition "
        "residual is retained.",
        "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    return {
        "status": validation["status"],
        "output_dir": output,
        **analysis.result,
        "validation": validation,
    }
