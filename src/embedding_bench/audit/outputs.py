"""Small output and validation helpers for public audit runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .protocol import is_spline_protocol, protocol_sha256


COMMON_FILES = {
    "resolved_protocol.yaml",
    "protocol_freeze_receipt.json",
    "resolved_input_manifest.json",
    "input_validation.json",
    "decomposition.csv",
    "finite_donor_recovery.parquet",
    "recovery_summary.csv",
    "fit_failure_registry.csv",
    "bootstrap_summary.csv",
    "validation.json",
    "run_manifest.json",
    "report.md",
}
SPLINE_FILES = {"material_gap_gate.csv"}
PLATT_FILES = {
    "gain_thresholds.csv",
    "matched_acceptance.csv",
    "recovery_boundaries.csv",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def validate_run_directory(path: str | Path) -> dict[str, Any]:
    root = Path(path).expanduser().resolve()
    required = set(COMMON_FILES)
    protocol_path = root / "resolved_protocol.yaml"
    protocol = (
        yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
        if protocol_path.is_file()
        else {}
    )
    required |= SPLINE_FILES if is_spline_protocol(protocol) else PLATT_FILES
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise ValueError(f"run directory is incomplete: {missing}")
    validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    receipt = json.loads(
        (root / "protocol_freeze_receipt.json").read_text(encoding="utf-8")
    )
    observed_protocol_sha = protocol_sha256(protocol)
    protocol_identity_pass = (
        observed_protocol_sha == str(receipt.get("protocol_sha256"))
        and observed_protocol_sha == str(manifest.get("protocol_sha256"))
    )
    checksum_failures = []
    for name, expected in manifest.get("output_checksums", {}).items():
        file_path = root / name
        if not file_path.is_file() or sha256_file(file_path) != expected:
            checksum_failures.append(name)
    status = (
        "PASS"
        if validation.get("status") == "PASS"
        and not missing
        and not checksum_failures
        and protocol_identity_pass
        else "FAIL"
    )
    return {
        "status": status,
        "run_directory": str(root),
        "missing_files": missing,
        "checksum_failures": checksum_failures,
        "protocol_identity_pass": protocol_identity_pass,
    }
