"""Generic finite-target-donor recovery over validated prediction tables."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np
import pandas as pd

from embedding_bench.calibration.correctness_spline import fit_spline
from embedding_bench.calibration.validation_evidence import stable_boundary_record
from embedding_bench.calibration.weighted_ridge_logistic import (
    fit_weighted_ridge_logistic,
)
from embedding_bench.estimands.brier import weighted_brier
from embedding_bench.uncertainty.seeds import stable_uint32


FIT_OK = {"PASS", "DEGENERATE_SINGLE_CLASS_FALLBACK"}
ESTIMATOR_LABELS = {
    "primary_spline": "PRIMARY_SPLINE",
    "platt_logit_ridge_c1": "PLATT_LOGIT_RIDGE_C1",
}
RAW_COLUMNS = [
    "scenario_id",
    "method_id",
    "estimator_id",
    "budget",
    "replicate_id",
    "donor_set_hash",
    "n_donors_fit",
    "n_cells_fit",
    "fit_status",
    "warning_code",
    "L0",
    "L_star",
    "L_b",
    "absolute_improvement",
    "recovery_fraction",
    "better_than_L0",
    "harm_relative_to_L0",
    "evaluation_labels_used_for_fit",
]
SUMMARY_COLUMNS = [
    "scenario_id",
    "method_id",
    "estimator_id",
    "budget",
    "n_replicates_expected",
    "n_replicates_finite",
    "finite_fraction",
    "median_L_b",
    "q025_L_b",
    "q975_L_b",
    "median_absolute_improvement",
    "q025_absolute_improvement",
    "q975_absolute_improvement",
    "median_recovery_fraction",
    "q025_recovery_fraction",
    "q975_recovery_fraction",
    "p_better_than_L0",
    "p_harm_relative_to_L0",
]


class RecoveryError(ValueError):
    """Raised when the finite-donor recovery contract cannot be executed."""


def _fit_mapping(
    estimator: str,
    confidence: np.ndarray,
    correctness: np.ndarray,
    weights: np.ndarray,
) -> tuple[Any | None, dict[str, Any]]:
    try:
        if estimator == "primary_spline":
            mapping = fit_spline(confidence, correctness, weights)
            if not bool(mapping.converged):
                return None, {
                    "fit_status": "FIT_FAILED",
                    "warning_code": "SPLINE_NONCONVERGENCE",
                }
            return mapping, {"fit_status": "PASS", "warning_code": ""}
        if estimator == "platt_logit_ridge_c1":
            mapping, info = fit_weighted_ridge_logistic(
                "PLATT_LOGIT_RIDGE_C1",
                confidence,
                correctness,
                weights,
                c=1.0,
            )
            return mapping, dict(info)
        raise RecoveryError(f"unsupported estimator: {estimator}")
    except Exception as exc:
        return None, {
            "fit_status": "FIT_FAILED",
            "warning_code": f"{type(exc).__name__}:{exc}",
        }


def donor_set_hash(donors: list[str]) -> str:
    return hashlib.sha256("|".join(donors).encode("utf-8")).hexdigest()


def deterministic_donor_order(
    donors: list[str],
    *,
    protocol_version: str,
    scenario_id: str,
    replicate_id: int,
    seed: int,
) -> list[str]:
    universe = sorted(map(str, donors))
    universe_hash = donor_set_hash(universe)
    derived = stable_uint32(
        "EMBEDDING_BENCH_AUDIT_V1",
        protocol_version,
        scenario_id,
        universe_hash,
        int(replicate_id),
        int(seed),
    )
    return (
        np.random.default_rng(derived)
        .permutation(np.asarray(universe, dtype=object))
        .astype(str)
        .tolist()
    )


def summarize_recovery(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    records: list[dict[str, Any]] = []
    keys = ["scenario_id", "method_id", "estimator_id", "budget"]
    for key, group in raw.groupby(keys, sort=True, observed=True):
        finite = group.loc[group.fit_status.isin(FIT_OK) & np.isfinite(group.L_b)]

        def quantile(column: str, probability: float) -> float:
            values = pd.to_numeric(finite[column], errors="coerce").dropna().to_numpy(float)
            return float(np.quantile(values, probability)) if len(values) else np.nan

        records.append(
            {
                "scenario_id": key[0],
                "method_id": key[1],
                "estimator_id": key[2],
                "budget": int(key[3]),
                "n_replicates_expected": int(len(group)),
                "n_replicates_finite": int(len(finite)),
                "finite_fraction": float(len(finite) / len(group)),
                "median_L_b": quantile("L_b", 0.5),
                "q025_L_b": quantile("L_b", 0.025),
                "q975_L_b": quantile("L_b", 0.975),
                "median_absolute_improvement": quantile("absolute_improvement", 0.5),
                "q025_absolute_improvement": quantile("absolute_improvement", 0.025),
                "q975_absolute_improvement": quantile("absolute_improvement", 0.975),
                "median_recovery_fraction": quantile("recovery_fraction", 0.5),
                "q025_recovery_fraction": quantile("recovery_fraction", 0.025),
                "q975_recovery_fraction": quantile("recovery_fraction", 0.975),
                "p_better_than_L0": (
                    float(finite.better_than_L0.mean()) if len(finite) else np.nan
                ),
                "p_harm_relative_to_L0": (
                    float(finite.harm_relative_to_L0.mean()) if len(finite) else np.nan
                ),
            }
        )
    return pd.DataFrame.from_records(records, columns=SUMMARY_COLUMNS)


def recovery_boundaries(summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario_id",
        "method_id",
        "estimator_id",
        "minimum_boundary_budget",
        "minimum_sustained_boundary_budget",
        "status",
        "robust_harm_units",
        "finite_fraction_min",
    ]
    if summary.empty:
        return pd.DataFrame(columns=columns)
    records: list[dict[str, Any]] = []
    for key, group in summary.groupby(
        ["scenario_id", "method_id", "estimator_id"],
        sort=True,
        observed=True,
    ):
        canonical = group.rename(
            columns={
                "scenario_id": "scenario",
                "method_id": "model_id",
            }
        )
        boundary = stable_boundary_record(canonical)
        records.append(
            {
                "scenario_id": key[0],
                "method_id": key[1],
                "estimator_id": key[2],
                **boundary,
                "robust_harm_units": int(
                    group.q975_absolute_improvement.lt(0).sum()
                ),
                "finite_fraction_min": float(group.finite_fraction.min()),
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def run_finite_donor_recovery(
    predictions: pd.DataFrame,
    decomposition: pd.DataFrame,
    gate: pd.DataFrame,
    protocol: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run frozen finite-donor recovery for material-headroom-positive pairs."""
    positive = gate.loc[gate.gate_status.eq("MATERIAL_HEADROOM_POSITIVE")]
    if positive.empty:
        empty_raw = pd.DataFrame(columns=RAW_COLUMNS)
        empty_summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
        empty_boundary = recovery_boundaries(empty_summary)
        failures = pd.DataFrame(
            columns=[
                "scenario_id",
                "method_id",
                "estimator_id",
                "budget",
                "replicate_id",
                "warning_code",
            ]
        )
        return empty_raw, empty_summary, empty_boundary, failures

    recovery = protocol["recovery"]
    budgets = list(map(int, recovery["donor_budgets"]))
    replicates = int(recovery["permutations"])
    seed = int(recovery["seed"])
    protocol_version = str(protocol["protocol_version"])
    records: list[dict[str, Any]] = []
    decomposition_index = decomposition.set_index(["scenario_id", "method_id"])

    for pair in positive.itertuples(index=False):
        scenario, method = str(pair.scenario_id), str(pair.method_id)
        frame = predictions.loc[
            predictions.scenario_id.eq(scenario)
            & predictions.method_id.eq(method)
        ]
        development = frame.loc[frame.role.eq("target_development")].copy()
        evaluation = frame.loc[frame.role.eq("target_evaluation")].copy()
        donors = sorted(development.donor_id.unique().astype(str))
        if any(budget > len(donors) for budget in budgets):
            raise RecoveryError(
                f"{scenario}/{method} has {len(donors)} development donors but "
                f"protocol requests budgets {budgets}"
            )
        metrics = decomposition_index.loc[(scenario, method)]
        l0, lstar = float(metrics.L0), float(metrics.L_star)
        denominator = l0 - lstar
        if denominator <= float(protocol["material_gap"]["delta"]):
            raise RecoveryError(f"non-positive pair entered recovery: {scenario}/{method}")

        for replicate_id in range(replicates):
            order = deterministic_donor_order(
                donors,
                protocol_version=protocol_version,
                scenario_id=scenario,
                replicate_id=replicate_id,
                seed=seed,
            )
            for budget in budgets:
                selected = order[:budget]
                training = development.loc[development.donor_id.isin(selected)]
                for estimator in recovery["estimators"]:
                    label = ESTIMATOR_LABELS[estimator]
                    mapping, info = _fit_mapping(
                        estimator,
                        training.confidence.to_numpy(float),
                        training.correctness.to_numpy(int),
                        training.analysis_weight.to_numpy(float),
                    )
                    fit_status = str(info.get("fit_status", "FIT_FAILED"))
                    warning_code = str(info.get("warning_code", ""))
                    prediction = (
                        mapping.predict(evaluation.confidence.to_numpy(float))
                        if mapping is not None and fit_status in FIT_OK
                        else np.full(len(evaluation), np.nan)
                    )
                    finite = bool(
                        mapping is not None
                        and fit_status in FIT_OK
                        and np.isfinite(prediction).all()
                    )
                    lb = (
                        weighted_brier(
                            evaluation.correctness.to_numpy(float),
                            prediction,
                            evaluation.analysis_weight.to_numpy(float),
                        )
                        if finite
                        else np.nan
                    )
                    improvement = l0 - lb if finite else np.nan
                    fraction = improvement / denominator if finite else np.nan
                    records.append(
                        {
                            "scenario_id": scenario,
                            "method_id": method,
                            "estimator_id": label,
                            "budget": budget,
                            "replicate_id": replicate_id,
                            "donor_set_hash": donor_set_hash(selected),
                            "n_donors_fit": len(selected),
                            "n_cells_fit": int(len(training)),
                            "fit_status": fit_status if finite else "FIT_FAILED",
                            "warning_code": warning_code
                            if warning_code
                            else ("" if finite else "NONFINITE_PREDICTION"),
                            "L0": l0,
                            "L_star": lstar,
                            "L_b": lb,
                            "absolute_improvement": improvement,
                            "recovery_fraction": fraction,
                            "better_than_L0": bool(finite and lb < l0),
                            "harm_relative_to_L0": bool(finite and lb > l0),
                            "evaluation_labels_used_for_fit": False,
                        }
                    )

    raw = pd.DataFrame.from_records(records, columns=RAW_COLUMNS)
    summary = summarize_recovery(raw)
    boundaries = recovery_boundaries(summary)
    failures = raw.loc[
        raw.fit_status.eq("FIT_FAILED"),
        [
            "scenario_id",
            "method_id",
            "estimator_id",
            "budget",
            "replicate_id",
            "warning_code",
        ],
    ].reset_index(drop=True)
    return raw, summary, boundaries, failures
