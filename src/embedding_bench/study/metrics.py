"""Dynamic pair, method and scenario summaries for academic reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from .config import MethodManifest


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    return float(np.average(values.to_numpy(float), weights=weights.to_numpy(float)))


def pair_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive target-evaluation metrics for every observed pair."""

    rows: list[dict[str, object]] = []
    evaluation = predictions.loc[predictions["role"].eq("target_evaluation")]
    for (scenario, method), pair in evaluation.groupby(
        ["scenario_id", "method_id"], sort=False, observed=True
    ):
        weights = pair["analysis_weight"].astype(float)
        correctness = pair["correctness"].astype(int)
        confidence = pair["confidence"].astype(float)
        if correctness.nunique() == 2:
            rank_auroc = float(
                roc_auc_score(correctness, confidence, sample_weight=weights)
            )
        else:
            rank_auroc = np.nan
        macro_f1 = np.nan
        if {"true_label", "predicted_class"}.issubset(pair.columns):
            macro_f1 = float(
                f1_score(
                    pair["true_label"].astype(str),
                    pair["predicted_class"].astype(str),
                    average="macro",
                    sample_weight=weights,
                    zero_division=0,
                )
            )
        rows.append(
            {
                "scenario_id": str(scenario),
                "method_id": str(method),
                "target_evaluation_cells": int(len(pair)),
                "target_evaluation_donors": int(pair["donor_id"].nunique()),
                "accuracy": _weighted_mean(correctness, weights),
                "macro_f1": macro_f1,
                "mean_confidence": _weighted_mean(confidence, weights),
                "raw_confidence_brier": _weighted_mean(
                    (correctness - confidence) ** 2, weights
                ),
                "correctness_rank_auroc": rank_auroc,
            }
        )
    return pd.DataFrame.from_records(rows)


def build_pair_summary(
    descriptive: pd.DataFrame,
    decomposition: pd.DataFrame,
    gate: pd.DataFrame,
    methods: tuple[MethodManifest, ...],
    method_order: tuple[str, ...],
    scenario_order: tuple[str, ...],
) -> pd.DataFrame:
    """Merge all stable pair-level endpoints without fixed method assumptions."""

    keys = ["scenario_id", "method_id"]
    if "material_gap_above_delta" in gate:
        # Keep the material-gap flag for panel A only. Each v2 recovery
        # mapping is screened separately against raw confidence.
        gate = gate.assign(
            gate_rule="material_gap_strictly_greater_than_delta",
            gate_status=np.where(
                gate.material_gap_above_delta,
                "MATERIAL_HEADROOM_POSITIVE",
                "NO_MATERIAL_GAP_TO_RECOVER",
            ),
        )
    flags = [c for c in gate if c.endswith("_above_delta")]
    overlap = (set(descriptive) & set(decomposition)) - set(keys)
    merged = descriptive.drop(columns=sorted(overlap)).merge(
        decomposition,
        on=["scenario_id", "method_id"],
        how="outer",
        validate="one_to_one",
    ).merge(
        gate[
            ["scenario_id", "method_id", "delta", "gate_rule", "gate_status", *flags]
        ],
        on=["scenario_id", "method_id"],
        how="left",
        validate="one_to_one",
    )
    metadata = pd.DataFrame(
        [
            {
                "method_id": method.method_id,
                "method_display_name": method.display_name,
                "method_kind": method.kind,
                "method_color": method.color or "",
            }
            for method in methods
        ]
    )
    merged = merged.merge(metadata, on="method_id", how="left", validate="many_to_one")
    method_position = {value: index for index, value in enumerate(method_order)}
    scenario_position = {value: index for index, value in enumerate(scenario_order)}
    merged["_method_order"] = merged["method_id"].map(method_position)
    merged["_scenario_order"] = merged["scenario_id"].map(scenario_position)
    if merged[["_method_order", "_scenario_order"]].isna().any().any():
        raise ValueError("pair summary contains an unregistered method or scenario")
    return (
        merged.sort_values(["_scenario_order", "_method_order"], kind="stable")
        .drop(columns=["_method_order", "_scenario_order"])
        .reset_index(drop=True)
    )


def method_summary(pair_summary: pd.DataFrame) -> pd.DataFrame:
    """Create one compact row per registered method."""

    rows: list[dict[str, object]] = []
    for (method, display_name, kind), frame in pair_summary.groupby(
        ["method_id", "method_display_name", "method_kind"],
        sort=False,
        observed=True,
    ):
        rows.append(
            {
                "method_id": method,
                "method_display_name": display_name,
                "method_kind": kind,
                "scenario_n": int(frame["scenario_id"].nunique()),
                "material_headroom_positive_n": int(
                    frame["gate_status"].eq("MATERIAL_HEADROOM_POSITIVE").sum()
                ),
                "median_accuracy": float(frame["accuracy"].median()),
                "median_raw_confidence_brier": float(
                    frame["raw_confidence_brier"].median()
                ),
                "median_Q": float(frame["Q"].median()),
                "median_M": float(frame["M"].median()),
                "median_material_gap": float(frame["material_gap"].median()),
            }
        )
    return pd.DataFrame.from_records(rows)


def scenario_summary(pair_summary: pd.DataFrame) -> pd.DataFrame:
    """Create one compact row per deployment scenario."""

    rows: list[dict[str, object]] = []
    for scenario, frame in pair_summary.groupby(
        "scenario_id", sort=False, observed=True
    ):
        rows.append(
            {
                "scenario_id": scenario,
                "method_n": int(frame["method_id"].nunique()),
                "material_headroom_positive_n": int(
                    frame["gate_status"].eq("MATERIAL_HEADROOM_POSITIVE").sum()
                ),
                "median_accuracy": float(frame["accuracy"].median()),
                "median_raw_confidence_brier": float(
                    frame["raw_confidence_brier"].median()
                ),
                "median_Q": float(frame["Q"].median()),
                "median_M": float(frame["M"].median()),
                "median_material_gap": float(frame["material_gap"].median()),
            }
        )
    return pd.DataFrame.from_records(rows)
