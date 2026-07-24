"""Content-addressed manifests and immutable artifact helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def content_run_id(config: dict[str, Any], input_hashes: list[str], code_version: str) -> str:
    return canonical_sha256({"config": config, "input_hashes": sorted(input_hashes), "code_version": code_version})[:16]


def ensure_new_artifact_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"artifact directory is immutable and already populated: {path}")
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

