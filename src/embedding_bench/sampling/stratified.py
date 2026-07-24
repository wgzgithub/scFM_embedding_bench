"""Donor/tissue/class deterministic sampling with auditable probabilities."""

from __future__ import annotations

import hashlib

import pandas as pd


class SamplingContractError(ValueError):
    """Raised when a synthetic record cannot be traced to a population stratum."""


REQUIRED_STRATUM_COLUMNS = ("cell_id", "donor", "tissue", "label", "population_stratum")


def _seed(seed: int, key: tuple[str, str, str]) -> int:
    digest = hashlib.sha256(f"{seed}|{'|'.join(key)}".encode()).hexdigest()
    return int(digest[:16], 16) % (2**32)


def deterministic_stratified_sample(population: pd.DataFrame, cap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample at most cap cells within every donor/tissue/frozen-class stratum."""
    if cap <= 0:
        raise SamplingContractError("cap must be positive")
    missing = set(REQUIRED_STRATUM_COLUMNS) - set(population.columns)
    if missing:
        raise SamplingContractError(f"population missing traceability fields: {sorted(missing)}")
    if population.cell_id.duplicated().any():
        raise SamplingContractError("population cell_id must be globally unique")
    rows: list[pd.DataFrame] = []
    audits: list[dict[str, object]] = []
    for key, group in population.groupby(["donor", "tissue", "label"], sort=True, observed=True):
        donor, tissue, label = (str(item) for item in key)
        n_population = len(group)
        chosen = group.sample(n=min(cap, n_population), random_state=_seed(seed, (donor, tissue, label)))
        chosen = chosen.sort_values("cell_id", kind="stable").copy()
        chosen["population_count"] = n_population
        chosen["sampled_count"] = len(chosen)
        chosen["inclusion_probability"] = len(chosen) / n_population
        chosen["sampling_seed"] = seed
        rows.append(chosen)
        audits.append({
            "donor": donor, "tissue": tissue, "label": label,
            "population_count": n_population, "sampled_count": len(chosen),
            "inclusion_probability": len(chosen) / n_population,
            "sampling_seed": seed, "sampled_cell_ids": ";".join(chosen.cell_id),
        })
    sampled = pd.concat(rows, ignore_index=True)
    if sampled.cell_id.duplicated().any():
        raise SamplingContractError("sampling produced duplicated cell identity")
    return sampled, pd.DataFrame.from_records(audits)
