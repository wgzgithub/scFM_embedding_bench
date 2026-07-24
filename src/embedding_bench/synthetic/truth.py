"""Independent population calculations for the score-controlled fixtures."""

from __future__ import annotations

import numpy as np

from .worlds import source_mapping, source_score, target_mapping, target_score, world_spec


def weighted_auroc_probability(score: np.ndarray, probability: np.ndarray) -> float:
    """Population AUROC by deterministic weighted pair comparison."""
    score = np.asarray(score, dtype=float)
    probability = np.asarray(probability, dtype=float)
    positive = probability / probability.sum()
    negative = (1.0 - probability) / (1.0 - probability).sum()
    comparison = (score[:, None] > score[None, :]).astype(float)
    comparison += 0.5 * (score[:, None] == score[None, :])
    return float(np.sum(comparison * positive[:, None] * negative[None, :]))


def population_truth(world: str, grid_size: int = 4001) -> dict[str, float | str]:
    """Evaluate known laws on a fixed quadrature grid, never an estimator fit."""
    uniforms = (np.arange(grid_size, dtype=float) + 0.5) / grid_size
    source_s = source_score(uniforms)
    target_s = target_score(world, uniforms)
    g_a = source_mapping(target_s)
    m_b = target_mapping(world, target_s)
    q = float(np.mean(m_b * (1.0 - m_b)))
    m = float(np.mean((m_b - g_a) ** 2))
    loss = float(np.mean(m_b * (1.0 - g_a) ** 2 + (1.0 - m_b) * g_a**2))
    residual = float(loss - q - m)
    rank_source = weighted_auroc_probability(source_s, source_mapping(source_s))
    rank_target = weighted_auroc_probability(target_s, m_b)
    return {
        "world": world,
        "population_Q": q,
        "population_M": m,
        "population_L": loss,
        "population_decomposition_residual": residual,
        "population_auroc_source": rank_source,
        "population_auroc_target": rank_target,
        "population_rank_gap": rank_target - rank_source,
        "expected_quadrant": str(world_spec(world)["expected_quadrant"]),
    }
