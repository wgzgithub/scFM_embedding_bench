"""Simple project workflow: register methods, validate, analyze and report."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

import pandas as pd
import yaml

from embedding_bench import __version__
from embedding_bench.audit.api import run_audit
from embedding_bench.audit.outputs import sha256_file
from embedding_bench.audit.protocol import default_protocol, freeze_protocol

from .assembly import AssembledStudy, assemble_study
from .config import (
    ALLOWED_METHOD_KINDS,
    IDENTIFIER,
    SCHEMA_VERSION,
    StudyConfig,
    StudyConfigError,
    load_study,
)
from .metrics import (
    build_pair_summary,
    method_summary,
    pair_metrics,
    scenario_summary,
)
from .reporting import render_academic_report


def _atomic_yaml(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _relative_or_absolute(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def initialize_study(
    directory: str | Path,
    *,
    project_id: str,
    title: str | None = None,
) -> Path:
    """Create a small, explicit study layout without embedding any model logic."""

    if not IDENTIFIER.fullmatch(project_id):
        raise StudyConfigError("project_id contains unsupported characters")
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name in ["methods", "data/predictions", "results/runs"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    protocol = default_protocol()
    (root / "protocol.yaml").write_text(
        yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8"
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "project_id": project_id,
        "title": title or project_id,
        "protocol": "protocol.yaml",
        "results_dir": "results",
        "methods": [],
        "analysis": {
            "require_complete_method_scenario_matrix": True,
            "scenario_order": [],
        },
        "figures": {
            "font_family": "Arial",
            "dpi": 600,
        },
    }
    _atomic_yaml(root / "study.yaml", payload)
    (root / "README.md").write_text(
        f"""# {title or project_id}

This directory is an EmbeddingBench study.

1. Register each method with `embedding-bench study add-method`.
2. Check contracts with `embedding-bench study validate`.
3. Run analysis and reporting with `embedding-bench study run`.
4. Inspect immutable runs under `results/runs/`.

Each method supplies saved cell-level predictions. Model inference remains
outside the analysis package.
""",
        encoding="utf-8",
    )
    return root


def add_method(
    study: str | Path,
    *,
    method_id: str,
    predictions: str | Path,
    display_name: str | None = None,
    kind: str = "scfm",
    color: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Register one new scFM or baseline without changing analysis code."""

    config_path = (
        Path(study).expanduser().resolve() / "study.yaml"
        if Path(study).expanduser().resolve().is_dir()
        else Path(study).expanduser().resolve()
    )
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not IDENTIFIER.fullmatch(method_id):
        raise StudyConfigError("method_id contains unsupported characters")
    if kind not in ALLOWED_METHOD_KINDS:
        raise StudyConfigError(f"unsupported method kind: {kind}")
    prediction_path = Path(predictions).expanduser().resolve()
    if not prediction_path.is_file():
        raise StudyConfigError(f"prediction table does not exist: {prediction_path}")
    existing = []
    for value in payload.get("methods", []):
        path = (config_path.parent / value).resolve()
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        existing.append(str(manifest["method_id"]))
    if method_id in existing:
        raise StudyConfigError(f"method already registered: {method_id}")
    manifest_path = config_path.parent / "methods" / f"{method_id}.yaml"
    if manifest_path.exists():
        archived = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        archived_prediction = Path(str(archived["predictions"])).expanduser()
        if not archived_prediction.is_absolute():
            archived_prediction = (manifest_path.parent / archived_prediction).resolve()
        if (
            str(archived.get("method_id")) != method_id
            or archived_prediction != prediction_path
        ):
            raise FileExistsError(
                f"inactive manifest conflicts with requested registration: {manifest_path}"
            )
    else:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "method_id": method_id,
            "display_name": display_name or method_id,
            "kind": kind,
            "predictions": _relative_or_absolute(prediction_path, manifest_path.parent),
            "metadata": metadata or {},
        }
        if color is not None:
            manifest["color"] = color
        _atomic_yaml(manifest_path, manifest)
    payload.setdefault("methods", []).append(
        _relative_or_absolute(manifest_path, config_path.parent)
    )
    _atomic_yaml(config_path, payload)
    load_study(config_path)
    return manifest_path


def remove_method(study: str | Path, method_id: str) -> Path:
    """Remove a method from the active registry while retaining its manifest."""

    config = load_study(study)
    retained: list[str] = []
    removed: Path | None = None
    for method, path in zip(config.methods, config.method_manifest_paths, strict=True):
        if method.method_id == method_id:
            removed = path
        else:
            retained.append(_relative_or_absolute(path, config.root))
    if removed is None:
        raise StudyConfigError(f"method is not registered: {method_id}")
    payload = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    payload["methods"] = retained
    _atomic_yaml(config.config_path, payload)
    return removed


def list_methods(study: str | Path) -> list[dict[str, Any]]:
    config = load_study(study)
    return [
        {
            "position": position,
            "method_id": method.method_id,
            "display_name": method.display_name,
            "kind": method.kind,
            "predictions": str(method.predictions),
            "manifest": str(method.manifest_path),
        }
        for position, method in enumerate(config.methods)
    ]


def validate_study(study: str | Path) -> dict[str, Any]:
    """Validate manifests, inputs, donor leakage and the method-scenario matrix."""

    config = load_study(study)
    assembled = assemble_study(config)
    return {
        "status": "PASS",
        "project_id": config.project_id,
        "method_count": len(assembled.method_order),
        "scenario_count": len(assembled.scenario_order),
        "pair_count": int(
            assembled.validated.frame.groupby(
                ["scenario_id", "method_id"], observed=True
            ).ngroups
        ),
        "method_order": list(assembled.method_order),
        "scenario_order": list(assembled.scenario_order),
        "complete_matrix_required": config.require_complete_matrix,
        "input_validation": assembled.validated.report,
        "inputs": list(assembled.input_manifest),
    }


def _run_identity(config: StudyConfig, assembled: AssembledStudy) -> tuple[str, str]:
    implementation = _implementation_hashes()
    payload = {
        "study": sha256_file(config.config_path),
        "protocol": sha256_file(config.protocol),
        "inputs": list(assembled.input_manifest),
        "package_version": __version__,
        "implementation": implementation,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}_{digest[:12]}", digest


def _implementation_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    paths = [
        package / "audit/input_schema.py",
        package / "audit/pipeline.py",
        package / "audit/protocol.py",
        package / "audit/recovery.py",
        package / "audit/endpoints_v2.py",
        package / "audit/recovery_v2.py",
        package / "calibration/class_conditional.py",
        package / "estimands/recovery_criteria.py",
        package / "estimands/selective_matched.py",
        package / "study/assembly.py",
        package / "study/config.py",
        package / "study/metrics.py",
        package / "study/reporting.py",
        package / "study/runner.py",
    ]
    return {
        str(path.relative_to(package)): sha256_file(path)
        for path in paths
    }


def _write_tables(
    run: Path,
    assembled: AssembledStudy,
    audit_result: Any,
    config: StudyConfig,
) -> dict[str, Path]:
    tables = run / "tables"
    tables.mkdir()
    descriptive = pair_metrics(assembled.validated.frame)
    pair = build_pair_summary(
        descriptive,
        audit_result.decomposition,
        audit_result.gate,
        config.methods,
        assembled.method_order,
        assembled.scenario_order,
    )
    method = method_summary(pair)
    scenario = scenario_summary(pair)
    recovery = audit_result.recovery_summary.copy()
    failures = pd.read_csv(audit_result.output_dir / "fit_failure_registry.csv")
    bootstrap = pd.read_csv(audit_result.output_dir / "bootstrap_summary.csv")
    outputs = {
        "pair_summary": tables / "pair_summary.csv",
        "method_summary": tables / "method_summary.csv",
        "scenario_summary": tables / "scenario_summary.csv",
        "recovery_summary": tables / "recovery_summary.csv",
        "fit_failure_registry": tables / "fit_failure_registry.csv",
        "bootstrap_summary": tables / "bootstrap_summary.csv",
    }
    pair.to_csv(outputs["pair_summary"], index=False)
    method.to_csv(outputs["method_summary"], index=False)
    scenario.to_csv(outputs["scenario_summary"], index=False)
    if audit_result.recovery_boundaries is not None:
        outputs["donor_counts"] = tables / "donor_counts.csv"
        recovery.to_csv(outputs["donor_counts"], index=False)
        recovery = audit_result.recovery_boundaries
        outputs["matched_acceptance"] = tables / "matched_acceptance.csv"
        audit_result.matched_acceptance.to_csv(outputs["matched_acceptance"], index=False)
    recovery.to_csv(outputs["recovery_summary"], index=False)
    failures.to_csv(outputs["fit_failure_registry"], index=False)
    bootstrap.to_csv(outputs["bootstrap_summary"], index=False)
    return outputs


def _snapshot_study(config: StudyConfig, destination: Path) -> None:
    payload = yaml.safe_load(config.config_path.read_text(encoding="utf-8"))
    payload["protocol"] = str(config.protocol)
    payload["results_dir"] = str(config.results_dir)
    payload["methods"] = [str(path) for path in config.method_manifest_paths]
    _atomic_yaml(destination, payload)


def _write_report(
    run: Path,
    config: StudyConfig,
    validation: dict[str, Any],
    figure_enabled: bool,
) -> None:
    (run / "README.md").write_text(
        f"""# EmbeddingBench study run

- Project: **{config.title}**
- Run ID: `{run.name}`
- Methods: {validation['method_count']}
- Scenarios: {validation['scenario_count']}
- Method–scenario pairs: {validation['pair_count']}
- Material-headroom-positive pairs: {validation['positive_pairs']}
- Figures rendered: {str(figure_enabled).lower()}
- Model or embedding inference: false

## Outputs

- `audit/`: frozen scientific audit and recovery artifacts
- `tables/`: pair, method, scenario, recovery, bootstrap and failure tables
- `figures/overview/`: dynamic PDF/600-dpi PNG report and source data
- `manifests/`: resolved study, inputs, checksums and run validation
""",
        encoding="utf-8",
    )


def run_study(
    study: str | Path,
    *,
    render_figures: bool = True,
) -> Path:
    """Run the complete reusable workflow with one immutable output directory."""

    config = load_study(study)
    assembled = assemble_study(config)
    run_id, identity = _run_identity(config, assembled)
    run = config.results_dir / "runs" / run_id
    run.mkdir(parents=True, exist_ok=False)
    (run / "inputs").mkdir()
    (run / "manifests").mkdir()
    _snapshot_study(config, run / "manifests/resolved_study.yaml")
    for method in config.methods:
        shutil.copy2(
            method.manifest_path,
            run / "manifests" / f"method_{method.method_id}.yaml",
        )
    combined = run / "inputs/combined_predictions.parquet"
    assembled.validated.frame.to_parquet(combined, index=False)
    _atomic_json(
        run / "manifests/input_manifest.json",
        {
            "status": "PASS",
            "method_order": list(assembled.method_order),
            "scenario_order": list(assembled.scenario_order),
            "inputs": list(assembled.input_manifest),
            "combined_predictions": {
                "path": str(combined),
                "rows": int(len(assembled.validated.frame)),
                "sha256": sha256_file(combined),
            },
        },
    )
    frozen = freeze_protocol(config.protocol, run / "protocol")
    audit = run_audit(
        combined,
        run / "protocol/resolved_protocol.yaml",
        run / "audit",
        protocol_sha256=frozen["protocol_sha256"],
    )
    if audit.status == "FAIL":
        raise RuntimeError("Audit validation failed")
    table_paths = _write_tables(run, assembled, audit, config)
    figure_manifest: dict[str, Any] | None = None
    if render_figures:
        pair = pd.read_csv(table_paths["pair_summary"])
        recovery = pd.read_csv(table_paths["recovery_summary"])
        figure_manifest = render_academic_report(
            pair,
            recovery,
            run / "figures/overview",
            method_order=assembled.method_order,
            scenario_order=assembled.scenario_order,
        )
    positive = int(
        audit.gate["material_gap_above_delta"].sum()
        if "material_gap_above_delta" in audit.gate
        else audit.gate["gate_status"].eq("MATERIAL_HEADROOM_POSITIVE").sum()
    )
    validation = {
        "status": "PASS",
        "project_id": config.project_id,
        "method_count": len(assembled.method_order),
        "scenario_count": len(assembled.scenario_order),
        "pair_count": len(audit.decomposition),
        "positive_pairs": positive,
        "complete_matrix": (
            len(audit.decomposition)
            == len(assembled.method_order) * len(assembled.scenario_order)
            if config.require_complete_matrix
            else None
        ),
        "audit_validation": audit.validation,
        "figures_rendered": render_figures,
        "figure_dynamic_method_count": (
            figure_manifest["method_count"] == len(assembled.method_order)
            if figure_manifest
            else None
        ),
        "model_or_embedding_inference_run": False,
    }
    _atomic_json(run / "manifests/validation.json", validation)
    _write_report(run, config, validation, render_figures)
    files = [
        path
        for path in sorted(run.rglob("*"))
        if path.is_file() and path.name != "run_manifest.json"
    ]
    manifest = {
        "status": "PASS",
        "package": "embedding-bench",
        "package_version": __version__,
        "project_id": config.project_id,
        "run_id": run_id,
        "run_identity_sha256": identity,
        "implementation_sha256": _implementation_hashes(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "method_order": list(assembled.method_order),
        "scenario_order": list(assembled.scenario_order),
        "model_or_embedding_inference_run": False,
        "files": {
            str(path.relative_to(run)): sha256_file(path) for path in files
        },
    }
    _atomic_json(run / "run_manifest.json", manifest)
    _atomic_json(
        config.results_dir / "active_run.json",
        {
            "project_id": config.project_id,
            "run_id": run_id,
            "run_directory": str(run),
            "run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        },
    )
    return run


def render_run(
    run_directory: str | Path,
    output_dir: str | Path,
) -> Path:
    """Render a new figure directory from frozen run tables only."""

    run = Path(run_directory).expanduser().resolve()
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    pair = pd.read_csv(run / "tables/pair_summary.csv")
    recovery = pd.read_csv(run / "tables/recovery_summary.csv")
    method_order = tuple(manifest["method_order"])
    scenario_order = tuple(manifest["scenario_order"])
    destination = Path(output_dir).expanduser().resolve()
    render_academic_report(
        pair,
        recovery,
        destination,
        method_order=method_order,
        scenario_order=scenario_order,
    )
    return destination


def validate_study_run(run_directory: str | Path) -> dict[str, Any]:
    """Verify every file recorded by the immutable study manifest."""

    run = Path(run_directory).expanduser().resolve()
    manifest_path = run / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"run manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = [
        name
        for name, expected in manifest.get("files", {}).items()
        if not (run / name).is_file() or sha256_file(run / name) != expected
    ]
    validation = json.loads(
        (run / "manifests/validation.json").read_text(encoding="utf-8")
    )
    return {
        "status": (
            "PASS"
            if manifest.get("status") == "PASS"
            and validation.get("status") == "PASS"
            and not failures
            else "FAIL"
        ),
        "run_directory": str(run),
        "checksum_failures": failures,
        "method_count": validation.get("method_count"),
        "scenario_count": validation.get("scenario_count"),
        "pair_count": validation.get("pair_count"),
    }
