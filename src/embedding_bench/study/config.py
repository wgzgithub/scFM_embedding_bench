"""Explicit, versioned configuration for a reusable EmbeddingBench study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml


SCHEMA_VERSION = "1.0"
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
ALLOWED_METHOD_KINDS = {"scfm", "baseline", "other"}


class StudyConfigError(ValueError):
    """Raised when a study or method manifest is invalid."""


@dataclass(frozen=True)
class MethodManifest:
    manifest_path: Path
    method_id: str
    display_name: str
    kind: str
    predictions: Path
    color: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class StudyConfig:
    root: Path
    config_path: Path
    project_id: str
    title: str
    protocol: Path
    results_dir: Path
    method_manifest_paths: tuple[Path, ...]
    methods: tuple[MethodManifest, ...]
    require_complete_matrix: bool
    scenario_order: tuple[str, ...]
    figure_font: str
    figure_dpi: int


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise StudyConfigError(f"configuration does not exist: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise StudyConfigError(f"configuration must be a YAML mapping: {path}")
    return payload


def _resolve(base: Path, value: str, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise StudyConfigError(f"{field} must be a non-empty path")
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _identifier(value: object, field: str) -> str:
    text = str(value or "").strip()
    if not IDENTIFIER.fullmatch(text):
        raise StudyConfigError(
            f"{field} must match {IDENTIFIER.pattern!r}; observed {text!r}"
        )
    return text


def load_method_manifest(path: str | Path) -> MethodManifest:
    manifest_path = Path(path).expanduser().resolve()
    payload = _load_yaml(manifest_path)
    if str(payload.get("schema_version")) != SCHEMA_VERSION:
        raise StudyConfigError(
            f"method manifest schema_version must be {SCHEMA_VERSION}: {manifest_path}"
        )
    method_id = _identifier(payload.get("method_id"), "method_id")
    display_name = str(payload.get("display_name") or method_id).strip()
    if not display_name:
        raise StudyConfigError("display_name cannot be empty")
    kind = str(payload.get("kind", "scfm")).strip().lower()
    if kind not in ALLOWED_METHOD_KINDS:
        raise StudyConfigError(
            f"kind must be one of {sorted(ALLOWED_METHOD_KINDS)}"
        )
    predictions = _resolve(
        manifest_path.parent, payload.get("predictions"), "predictions"
    )
    if not predictions.is_file():
        raise StudyConfigError(
            f"prediction table for {method_id} does not exist: {predictions}"
        )
    color = payload.get("color")
    if color is not None:
        color = str(color).strip()
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
            raise StudyConfigError("color must be a six-digit hexadecimal value")
    metadata = payload.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise StudyConfigError("method metadata must be a mapping")
    return MethodManifest(
        manifest_path=manifest_path,
        method_id=method_id,
        display_name=display_name,
        kind=kind,
        predictions=predictions,
        color=color,
        metadata=dict(metadata),
    )


def load_study(source: str | Path) -> StudyConfig:
    supplied = Path(source).expanduser().resolve()
    config_path = supplied / "study.yaml" if supplied.is_dir() else supplied
    root = config_path.parent
    payload = _load_yaml(config_path)
    if str(payload.get("schema_version")) != SCHEMA_VERSION:
        raise StudyConfigError(
            f"study schema_version must be {SCHEMA_VERSION}"
        )
    project_id = _identifier(payload.get("project_id"), "project_id")
    title = str(payload.get("title") or project_id).strip()
    protocol = _resolve(root, payload.get("protocol", "protocol.yaml"), "protocol")
    if not protocol.is_file():
        raise StudyConfigError(f"protocol does not exist: {protocol}")
    results_dir = _resolve(
        root, payload.get("results_dir", "results"), "results_dir"
    )
    manifest_values = payload.get("methods", [])
    if not isinstance(manifest_values, list):
        raise StudyConfigError("methods must be an ordered list of manifest paths")
    manifest_paths = tuple(
        _resolve(root, value, "methods[]") for value in manifest_values
    )
    if len(set(manifest_paths)) != len(manifest_paths):
        raise StudyConfigError("method manifest paths must be unique")
    methods = tuple(load_method_manifest(path) for path in manifest_paths)
    method_ids = [method.method_id for method in methods]
    if len(set(method_ids)) != len(method_ids):
        raise StudyConfigError("method_id values must be unique")
    analysis = payload.get("analysis") or {}
    figures = payload.get("figures") or {}
    if not isinstance(analysis, dict) or not isinstance(figures, dict):
        raise StudyConfigError("analysis and figures must be mappings")
    scenario_order = analysis.get("scenario_order") or []
    if not isinstance(scenario_order, list) or len(set(scenario_order)) != len(
        scenario_order
    ):
        raise StudyConfigError("analysis.scenario_order must be a unique list")
    figure_dpi = int(figures.get("dpi", 600))
    if figure_dpi != 600:
        raise StudyConfigError("public academic figures require dpi: 600")
    figure_font = str(figures.get("font_family", "Arial")).strip()
    if figure_font != "Arial":
        raise StudyConfigError("public academic figures require font_family: Arial")
    return StudyConfig(
        root=root,
        config_path=config_path,
        project_id=project_id,
        title=title,
        protocol=protocol,
        results_dir=results_dir,
        method_manifest_paths=manifest_paths,
        methods=methods,
        require_complete_matrix=bool(
            analysis.get("require_complete_method_scenario_matrix", True)
        ),
        scenario_order=tuple(str(value) for value in scenario_order),
        figure_font=figure_font,
        figure_dpi=figure_dpi,
    )
