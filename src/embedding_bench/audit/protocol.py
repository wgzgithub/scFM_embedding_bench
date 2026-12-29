"""Versioned protocols for the public reliability audit."""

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


DEFAULT_PROTOCOL_VERSION = "2.0.0"
PROTOCOL_FILES = {"1.0.0": "default_v1.yaml", "2.0.0": "default_v2.yaml"}
GLOBAL_ESTIMATORS = {"global_platt", "natural_cubic_spline"}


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


def default_protocol(version: str = DEFAULT_PROTOCOL_VERSION) -> dict[str, Any]:
    """Return the packaged default for one supported protocol version."""
    if version not in PROTOCOL_FILES:
        raise ProtocolError(
            f"unsupported protocol_version {version!r}; "
            f"supported: {sorted(PROTOCOL_FILES)}"
        )
    resource = files("embedding_bench.audit.protocols").joinpath(
        PROTOCOL_FILES[version]
    )
    return yaml.safe_load(resource.read_text(encoding="utf-8"))


def load_protocol(source: str | Path | Mapping[str, Any] | None) -> dict[str, Any]:
    """Fill a full or partial protocol from the default of its own version."""
    if source is None:
        supplied: dict[str, Any] = {}
    elif isinstance(source, Mapping):
        supplied = dict(source)
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ProtocolError(f"protocol does not exist: {path}")
        supplied = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    version = str(supplied.get("protocol_version", DEFAULT_PROTOCOL_VERSION))
    resolved = _deep_merge(default_protocol(version), supplied)
    validate_protocol(resolved)
    return resolved


def is_spline_protocol(protocol: Mapping[str, Any]) -> bool:
    """True for protocol 1.0.0, the initial spline analysis."""
    return str(protocol.get("protocol_version")) == "1.0.0"


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    if is_spline_protocol(protocol):
        _validate_v1(protocol)
    else:
        _validate_v2(protocol)


def _validate_v1(protocol: Mapping[str, Any]) -> None:
    if protocol["input"].get("weighting") not in {"donor_equal", "provided"}:
        raise ProtocolError("input.weighting must be donor_equal or provided")
    if protocol["mappings"].get("source_estimator") != "primary_spline":
        raise ProtocolError("protocol 1.0.0 source_estimator must be primary_spline")
    if protocol["mappings"].get("target_reference_estimator") != "primary_spline":
        raise ProtocolError("protocol 1.0.0 target reference must be primary_spline")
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
    _validate_counts(protocol["recovery"], "donor_budgets", "permutations")
    _validate_uncertainty(protocol)


def _validate_counts(
    recovery: Mapping[str, Any], counts_key: str, replicates_key: str
) -> None:
    counts = [int(value) for value in recovery.get(counts_key) or []]
    if not counts or any(value <= 0 for value in counts):
        raise ProtocolError(f"recovery.{counts_key} must be positive")
    if counts != sorted(set(counts)):
        raise ProtocolError(f"recovery.{counts_key} must be sorted and unique")
    if int(recovery.get(replicates_key, 0)) <= 0:
        raise ProtocolError(f"recovery.{replicates_key} must be positive")


def _validate_uncertainty(protocol: Mapping[str, Any]) -> None:
    if protocol["uncertainty"].get("unit") != "donor":
        raise ProtocolError("cell bootstrap is prohibited; uncertainty.unit must be donor")
    if int(protocol["uncertainty"].get("bootstrap_replicates", 0)) <= 0:
        raise ProtocolError("bootstrap_replicates must be positive")


def _reject_unknown_fields(
    supplied: Mapping[str, Any], known: Mapping[str, Any], prefix: str = ""
) -> None:
    """A misspelled or 1.0.0 field would otherwise be ignored without notice."""
    for key, value in supplied.items():
        if key not in known:
            raise ProtocolError(
                f"unknown field {prefix}{key} in protocol 2.0.0; protocols written "
                "for 1.0.0 must state protocol_version: 1.0.0"
            )
        if isinstance(known[key], Mapping):
            if not isinstance(value, Mapping):
                raise ProtocolError(f"{prefix}{key} must be a mapping")
            _reject_unknown_fields(value, known[key], f"{prefix}{key}.")


def _fractions(values: Any, name: str) -> None:
    numbers = [float(value) for value in values or []]
    if not numbers or any(not 0 < value <= 1 for value in numbers):
        raise ProtocolError(f"{name} must lie in (0, 1]")
    if numbers != sorted(set(numbers)):
        raise ProtocolError(f"{name} must be sorted and unique")


def _validate_v2(protocol: Mapping[str, Any]) -> None:
    default = default_protocol("2.0.0")
    _reject_unknown_fields(protocol, default)
    if protocol["input"]["weighting"] not in {"auto", "donor_equal", "provided"}:
        raise ProtocolError("input.weighting must be auto, donor_equal or provided")
    mappings = protocol["mappings"]
    for field in ("source_estimator", "target_estimator"):
        if mappings[field] not in GLOBAL_ESTIMATORS:
            raise ProtocolError(
                f"mappings.{field} must be one of {sorted(GLOBAL_ESTIMATORS)}"
            )
    if mappings["type_specific_estimator"] not in {"type_specific_platt", "none"}:
        raise ProtocolError(
            "mappings.type_specific_estimator must be type_specific_platt or none"
        )
    if int(mappings["type_specific_minimum_cells"]) < 2:
        raise ProtocolError("mappings.type_specific_minimum_cells must be at least 2")
    if protocol["gain_threshold"]["rule"] != "strict_greater_than":
        raise ProtocolError("gain_threshold.rule must be strict_greater_than")
    if not 0 <= float(protocol["gain_threshold"]["delta"]) < 1:
        raise ProtocolError("gain_threshold.delta must be within [0, 1)")
    _fractions(protocol["matched_acceptance"]["fractions"], "matched_acceptance.fractions")
    recovery = protocol["recovery"]
    if recovery["comparator"] != "raw_msp":
        raise ProtocolError("recovery.comparator must be raw_msp")
    if not recovery["mappings"] or set(recovery["mappings"]) - {"global", "type_specific"}:
        raise ProtocolError("recovery.mappings must list global and/or type_specific")
    _validate_counts(recovery, "donor_counts", "orderings")
    _fractions(recovery["target_fractions"], "recovery.target_fractions")
    if recovery["criterion"] != default["recovery"]["criterion"]:
        raise ProtocolError(
            "recovery.criterion is fixed in protocol 2.0.0: "
            f"{default['recovery']['criterion']}"
        )
    _validate_uncertainty(protocol)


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
