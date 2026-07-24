"""Numerical invariants, including raw-score rank invariance."""

from __future__ import annotations

import numpy as np

from embedding_bench.estimands.rank import rank_endpoints


def validate_probabilities(probabilities: np.ndarray, tolerance: float = 1e-8) -> dict[str, object]:
    probabilities = np.asarray(probabilities, float)
    passed = bool(np.all(probabilities >= -tolerance) and np.allclose(probabilities.sum(axis=1), 1.0, atol=tolerance))
    return {"status": "PASS" if passed else "FAIL", "min_probability": float(probabilities.min()), "max_sum_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1.0)))}


def monotone_invariance(score: np.ndarray, correctness: np.ndarray, weights: np.ndarray, tolerance: float = 1e-10) -> dict[str, object]:
    transformations = {
        "identity": np.asarray(score, float),
        "logit": np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6))),
        "positive_affine": 3.0 * np.asarray(score, float) + 7.0,
        "sigmoid": 1.0 / (1.0 + np.exp(-4.0 * (np.asarray(score, float) - 0.5))),
    }
    reference = rank_endpoints(transformations["identity"], correctness, weights)
    compared = {name: rank_endpoints(value, correctness, weights) for name, value in transformations.items()}
    invariant = all(abs(endpoint["auroc"] - reference["auroc"]) <= tolerance and abs(endpoint["average_precision"] - reference["average_precision"]) <= tolerance and abs(endpoint["aurc"] - reference["aurc"]) <= tolerance for endpoint in compared.values())
    return {"status": "PASS" if invariant else "FAIL", "tolerance": tolerance, "metrics": compared}
