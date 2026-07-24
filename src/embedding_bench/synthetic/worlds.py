"""Predeclared score/correctness mechanisms for synthetic validation.

The functions below are frozen mechanism definitions, not values selected after
examining a run.  They only produce artificial score and correctness laws.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def expit(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(value, -35.0, 35.0)))


def _source_mapping(score: np.ndarray) -> np.ndarray:
    return expit(11.0 * (score - 0.53))


def _target_mapping(name: str, score: np.ndarray) -> np.ndarray:
    if name == "perfect_transport":
        return _source_mapping(score)
    if name == "mapping_drift_only":
        # Same ordered score support, shifted probability ruler.
        return expit(11.0 * (score - 0.37))
    if name == "information_loss_only":
        # The target is constrained near the source decision boundary.  Its
        # conditional mapping remains the source mapping, so M is zero in
        # population despite high irreducible correctness uncertainty.
        return _source_mapping(score)
    if name == "joint_failure":
        return expit(4.0 * (score - 0.20))
    raise KeyError(name)


def _target_score(name: str, uniforms: np.ndarray) -> np.ndarray:
    if name in {"perfect_transport", "mapping_drift_only"}:
        return uniforms
    if name == "information_loss_only":
        return 0.50 + 0.065 * (uniforms - 0.5)
    if name == "joint_failure":
        return 0.50 + 0.16 * (uniforms - 0.5)
    raise KeyError(name)


WORLD_SPECS: dict[str, dict[str, object]] = {
    "perfect_transport": {
        "expected_quadrant": "low_Q_low_M",
        "expected_rank_behavior": "near_zero_gap",
        "description": "Shared informative source/target correctness mapping.",
    },
    "mapping_drift_only": {
        "expected_quadrant": "low_Q_high_M",
        "expected_rank_behavior": "near_zero_gap",
        "description": "Ordered score is retained while target mapping shifts.",
    },
    "information_loss_only": {
        "expected_quadrant": "high_Q_low_M",
        "expected_rank_behavior": "target_near_random",
        "description": "Target score support is compressed around the decision boundary.",
    },
    "joint_failure": {
        "expected_quadrant": "high_Q_high_M",
        "expected_rank_behavior": "target_degraded",
        "description": "Target support is compressed and its mapping drifts.",
    },
}


def world_spec(name: str) -> dict[str, object]:
    if name not in WORLD_SPECS:
        raise KeyError(f"unknown synthetic world: {name}")
    return dict(WORLD_SPECS[name])


def source_score(uniforms: np.ndarray) -> np.ndarray:
    return np.asarray(uniforms, dtype=float)


def target_score(name: str, uniforms: np.ndarray) -> np.ndarray:
    return _target_score(name, np.asarray(uniforms, dtype=float))


def source_mapping(score: np.ndarray) -> np.ndarray:
    return _source_mapping(np.asarray(score, dtype=float))


def target_mapping(name: str, score: np.ndarray) -> np.ndarray:
    return _target_mapping(name, np.asarray(score, dtype=float))
