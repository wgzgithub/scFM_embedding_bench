"""One versioned protocol for the public reliability audit."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from importlib.resources import files
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from embedding_bench import __version__


class ProtocolError(ValueError):
    """Raised for an invalid or mutated audit protocol."""


def _deep_merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    output = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(output.get(key), dict):
            output[key] = _deep_merge(output[key], value)
        else:
            output[key] = deepcopy(value)
    return output


def default_protocol() -> dict[str, Any]:
    resource = files("embedding_bench.audit.protocols").joinpath("default_v1.yaml")
    return yaml.safe_load(resource.read_text(encoding="utf-8"))


def load_protocol(source: str | Path | Mapping[str, Any] | None) -> dict[str, Any]:
    if source is None:
        supplied: dict[str, Any] = {}
    elif isinstance(source, Mapping):
        supplied = dict(source)
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ProtocolError(f"protocol does not exist: {path}")
        supplied = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    resolved = _deep_merge(default_protocol(), supplied)
    validate_protocol(resolved)
    return resolved


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    if str(protocol.get("protocol_version")) != "1.0.0":
        raise ProtocolError("v0.1.0 accepts protocol_version 1.0.0 only")
    if protocol["input"].get("weighting") not in {"donor_equal", "provided"}:
        raise ProtocolError("input.weighting must be donor_equal or provided")
    if protocol["mappings"].get("source_estimator") != "primary_spline":
        raise ProtocolError("v0.1.0 source_estimator must be primary_spline")
    if protocol["mappings"].get("target_reference_estimator") != "primary_spline":
        raise ProtocolError("v0.1.0 target reference must be primary_spline")
    if protocol["material_gap"].get("rule") != "strict_greater_than":
        raise ProtocolError("material-gap rule must be strict_greater_than")
    delta = float(protocol["material_gap"].get("delta"))
    if not 0 <= delta < 1:
        raise ProtocolError("material-gap delta must be within [0, 1)")
    estimators = list(protocol["recovery"].get("estimators", []))
    if not estimators or set(estimators) - {
        "primary_spline",
        "platt_logit_ridge_c1",
    }:
        raise ProtocolError("unsupported recovery estimator")
    budgets = list(protocol["recovery"].get("donor_budgets", []))
    if not budgets or any(int(value) <= 0 for value in budgets):
        raise ProtocolError("recovery donor budgets must be positive")
    if [int(value) for value in budgets] != sorted(set(map(int, budgets))):
        raise ProtocolError("recovery donor budgets must be sorted and unique")
    if int(protocol["recovery"].get("permutations", 0)) <= 0:
        raise ProtocolError("recovery.permutations must be positive")
    if protocol["uncertainty"].get("unit") != "donor":
        raise ProtocolError("cell bootstrap is prohibited; uncertainty.unit must be donor")
    if int(protocol["uncertainty"].get("bootstrap_replicates", 0)) <= 0:
        raise ProtocolError("bootstrap_replicates must be positive")


def protocol_bytes(protocol: Mapping[str, Any]) -> bytes:
    return yaml.safe_dump(
        dict(protocol), sort_keys=True, allow_unicode=True
    ).encode("utf-8")


def protocol_sha256(protocol: Mapping[str, Any]) -> str:
    return hashlib.sha256(protocol_bytes(protocol)).hexdigest()


def freeze_protocol(
    source: str | Path | Mapping[str, Any] | None,
    output_dir: str | Path,
) -> dict[str, Any]:
    resolved = load_protocol(source)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    raw = protocol_bytes(resolved)
    digest = hashlib.sha256(raw).hexdigest()
    (destination / "resolved_protocol.yaml").write_bytes(raw)
    (destination / "protocol_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    receipt = {
        "package_version": __version__,
        "protocol_version": str(resolved["protocol_version"]),
        "protocol_sha256": digest,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_started": False,
        "metrics_computed_before_freeze": False,
    }
    (destination / "protocol_freeze_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "protocol": resolved,
        "protocol_sha256": digest,
        "receipt": receipt,
        "output_dir": destination,
    }


def verify_protocol_hash(
    protocol: Mapping[str, Any], expected_sha256: str | None
) -> str:
    observed = protocol_sha256(protocol)
    if expected_sha256 is not None and observed != str(expected_sha256):
        raise ProtocolError(
            f"protocol SHA256 mismatch: expected {expected_sha256}, observed {observed}"
        )
    return observed
