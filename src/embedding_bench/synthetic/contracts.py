"""Contracts and constants for deliberately non-biological synthetic fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


FROZEN_CLASSES = ("T", "B", "NK/ILC", "monocyte/macrophage", "dendritic")
SYNTHETIC_TISSUES = ("source", "target")
SYNTHETIC_PREFIX = "SYN_"


class SyntheticScopeError(ValueError):
    """Raised when a synthetic profile tries to refer to a real-data resource."""


@dataclass(frozen=True)
class SyntheticFixtureContract:
    seed: int = 20260714
    donor_count: int = 19
    population_cells_per_stratum: int = 80
    embedding_dimensions: int = 8
    generator_version: str = "synthetic-core-1.0.0"


def require_synthetic_profile(profile: str, paths: list[str | Path] | None = None) -> None:
    """Reject real-data paths before any fixture generation is attempted."""
    if profile != "synthetic-test":
        raise SyntheticScopeError("Phase 4 only permits profile=synthetic-test")
    forbidden = ("gse299043", ".h5ad", "aida", "checkpoint", "model_assets", "uce")
    for value in paths or []:
        lowered = str(value).lower()
        if any(token in lowered for token in forbidden):
            raise SyntheticScopeError(f"synthetic profile may not read real/model path: {value}")
