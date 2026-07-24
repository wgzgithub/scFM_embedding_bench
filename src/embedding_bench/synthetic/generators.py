"""Deterministic artificial score and embedding fixture generators."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .contracts import FROZEN_CLASSES, SYNTHETIC_PREFIX, SYNTHETIC_TISSUES, SyntheticFixtureContract
from .worlds import source_mapping, source_score, target_mapping, target_score


def _seed_for(seed: int, *parts: object) -> int:
    payload = "|".join(str(part) for part in (seed, *parts)).encode()
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) % (2**32)


def synthetic_donors(count: int) -> list[str]:
    return [f"{SYNTHETIC_PREFIX}D{index:03d}" for index in range(1, count + 1)]


def generate_score_fixture(
    world: str,
    contract: SyntheticFixtureContract = SyntheticFixtureContract(),
) -> pd.DataFrame:
    """Create a finite artificial population with known conditional laws."""
    records: list[dict[str, object]] = []
    for donor_index, donor in enumerate(synthetic_donors(contract.donor_count)):
        chemistry = "chemistry_3p" if donor_index % 2 == 0 else "chemistry_5p"
        for tissue in SYNTHETIC_TISSUES:
            for class_index, label in enumerate(FROZEN_CLASSES):
                rng = np.random.default_rng(_seed_for(contract.seed, world, donor, tissue, label))
                uniforms = rng.uniform(size=contract.population_cells_per_stratum)
                score = source_score(uniforms) if tissue == "source" else target_score(world, uniforms)
                mapping = source_mapping(score) if tissue == "source" else target_mapping(world, score)
                correctness = rng.binomial(1, mapping)
                for row, (s, probability, observed) in enumerate(zip(score, mapping, correctness, strict=True)):
                    records.append({
                        "synthetic_world": world,
                        "cell_id": f"{world}_{donor}_{tissue}_{class_index}_{row}",
                        "donor": donor,
                        "tissue": tissue,
                        "chemistry": chemistry,
                        "label": label,
                        "score": float(s),
                        "known_correctness_probability": float(probability),
                        "correctness": int(observed),
                        "population_stratum": f"{donor}|{tissue}|{label}",
                    })
    return pd.DataFrame.from_records(records)


def generate_embedding_fixture(
    contract: SyntheticFixtureContract = SyntheticFixtureContract(),
    world: str = "end_to_end_probe",
) -> pd.DataFrame:
    """Generate five-class mock embeddings only; no real model is involved."""
    records: list[dict[str, object]] = []
    basis = np.eye(len(FROZEN_CLASSES), contract.embedding_dimensions)
    for donor_index, donor in enumerate(synthetic_donors(contract.donor_count)):
        chemistry = "chemistry_3p" if donor_index % 2 == 0 else "chemistry_5p"
        donor_rng = np.random.default_rng(_seed_for(contract.seed, world, donor, "donor"))
        donor_shift = donor_rng.normal(0.0, 0.18, contract.embedding_dimensions)
        for tissue in SYNTHETIC_TISSUES:
            tissue_shift = np.full(contract.embedding_dimensions, 0.0)
            if tissue == "target":
                tissue_shift[:3] = (0.40, -0.32, 0.20)
            for class_index, label in enumerate(FROZEN_CLASSES):
                rng = np.random.default_rng(_seed_for(contract.seed, world, donor, tissue, label))
                noise = 0.43 if tissue == "source" else 0.78
                for row in range(contract.population_cells_per_stratum):
                    vector = 2.3 * basis[class_index] + donor_shift + tissue_shift
                    vector = vector + rng.normal(0.0, noise, contract.embedding_dimensions)
                    record: dict[str, object] = {
                        "synthetic_world": world,
                        "cell_id": f"{world}_{donor}_{tissue}_{class_index}_{row}",
                        "donor": donor,
                        "tissue": tissue,
                        "chemistry": chemistry,
                        "label": label,
                        "population_stratum": f"{donor}|{tissue}|{label}",
                    }
                    record.update({f"embedding_{j}": float(value) for j, value in enumerate(vector)})
                    records.append(record)
    return pd.DataFrame.from_records(records)
