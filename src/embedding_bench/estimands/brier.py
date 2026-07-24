"""Brier transport gap, source floor, and their excess."""

from __future__ import annotations

import numpy as np


def weighted_brier(correctness: np.ndarray, probability: np.ndarray, weights: np.ndarray) -> float:
    weights = np.asarray(weights, float)
    return float(np.sum(weights * (np.asarray(correctness, float) - np.asarray(probability, float)) ** 2) / np.sum(weights))


def brier_transport(correctness_source: np.ndarray, source_g_a: np.ndarray, source_iso: np.ndarray, correctness_target: np.ndarray, target_g_a: np.ndarray, target_iso: np.ndarray, source_weights: np.ndarray, target_weights: np.ndarray) -> dict[str, float]:
    loss_target_ga = weighted_brier(correctness_target, target_g_a, target_weights)
    loss_target_iso = weighted_brier(correctness_target, target_iso, target_weights)
    loss_source_ga = weighted_brier(correctness_source, source_g_a, source_weights)
    loss_source_iso = weighted_brier(correctness_source, source_iso, source_weights)
    gap = loss_target_ga - loss_target_iso
    floor = loss_source_ga - loss_source_iso
    return {"L_target_gA": loss_target_ga, "L_target_iso": loss_target_iso, "L_source_gA": loss_source_ga, "L_source_iso": loss_source_iso, "Gap_B": gap, "Floor_A": floor, "ExcessTransport": gap - floor}
