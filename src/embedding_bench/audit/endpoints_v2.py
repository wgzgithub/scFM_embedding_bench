"""Endpoints of protocol 2.0.0.

One combination is one method in one deployment scenario. The source mapping is
fitted on source-mapping donors and the global and type-specific target mappings
on all target-development donors. Every reported value is computed on
target-evaluation donors, which no fit uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping
import zlib

import numpy as np
import pandas as pd

from embedding_bench.calibration.class_conditional import (
    ClassConditionalPlatt,
    PlattMap,
    fit_class_conditional_platt,
    fit_platt,
    logit_clip,
)
from embedding_bench.calibration.correctness_spline import (
    SplineCorrectnessEstimator,
    fit_spline,
)
from embedding_bench.estimands.brier import weighted_brier
from embedding_bench.estimands.decomposition import qm_decomposition
from embedding_bench.estimands.rank import weighted_auroc
from embedding_bench.estimands.selective_matched import risk_at_coverage, score_order


@dataclass(frozen=True)
class RoleData:
    """Cells of one role as arrays, in table order."""

    confidence: np.ndarray
    logit: np.ndarray
    correctness: np.ndarray
    weight: np.ndarray
    donor: np.ndarray
    predicted_class: np.ndarray | None

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> RoleData:
        confidence = frame.confidence.to_numpy(float)
        return cls(
            confidence=confidence,
            logit=logit_clip(confidence),
            correctness=frame.correctness.to_numpy(float),
            weight=frame.analysis_weight.to_numpy(float),
            donor=frame.donor_id.to_numpy().astype(str),
            predicted_class=(
                frame.predicted_class.to_numpy().astype(str)
                if "predicted_class" in frame.columns
                else None
            ),
        )

    def take(self, cells: np.ndarray) -> RoleData:
        return RoleData(
            self.confidence[cells],
            self.logit[cells],
            self.correctness[cells],
            self.weight[cells],
            self.donor[cells],
            None if self.predicted_class is None else self.predicted_class[cells],
        )

    def brier(self, probability: np.ndarray) -> float:
        return weighted_brier(self.correctness, probability, self.weight)


@dataclass(frozen=True)
class GlobalPlatt:
    platt: PlattMap

    def predict(self, data: RoleData) -> np.ndarray:
        return self.platt.predict(data.logit)


@dataclass(frozen=True)
class GlobalSpline:
    spline: SplineCorrectnessEstimator

    def predict(self, data: RoleData) -> np.ndarray:
        return self.spline.predict(data.confidence)


@dataclass(frozen=True)
class TypeSpecificPlatt:
    """One Platt mapping per predicted type, with global Platt as the fallback."""

    platt: ClassConditionalPlatt

    def predict(self, data: RoleData) -> np.ndarray:
        return self.platt.predict(data.logit, data.predicted_class)

    def has_own_mapping(self, data: RoleData) -> np.ndarray:
        return np.isin(data.predicted_class, list(self.platt.fitted_classes))


def fit_global(data: RoleData, estimator: str) -> GlobalPlatt | GlobalSpline:
    if estimator == "global_platt":
        return GlobalPlatt(fit_platt(data.logit, data.correctness, data.weight))
    if estimator == "natural_cubic_spline":
        spline = fit_spline(
            data.confidence, data.correctness.astype(int), data.weight
        )
        if not spline.converged:
            raise ValueError("natural cubic spline did not converge")
        return GlobalSpline(spline)
    raise ValueError(f"unsupported global estimator: {estimator}")


def fit_target_mappings(
    data: RoleData,
    names: Iterable[str],
    protocol: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Exception]]:
    """Fit the named target mappings; return fitted mappings and any failures."""
    settings = protocol["mappings"]
    names = set(names)
    fitted: dict[str, Any] = {}
    failures: dict[str, Exception] = {}
    if "type_specific" in names:
        try:
            fitted["type_specific"] = TypeSpecificPlatt(
                fit_class_conditional_platt(
                    data.logit,
                    data.correctness,
                    data.weight,
                    data.predicted_class,
                    min_cells=int(settings["type_specific_minimum_cells"]),
                )
            )
        except Exception as exc:
            failures["type_specific"] = exc
    if "global" in names:
        estimator = settings["target_estimator"]
        if estimator == "global_platt" and "type_specific" in fitted:
            # The fallback inside the type-specific fit is this same global fit.
            fitted["global"] = GlobalPlatt(fitted["type_specific"].platt.global_map)
        else:
            try:
                fitted["global"] = fit_global(data, estimator)
            except Exception as exc:
                failures["global"] = exc
    return fitted, failures


def type_specific_status(
    predictions: pd.DataFrame, protocol: Mapping[str, Any]
) -> str:
    if protocol["mappings"]["type_specific_estimator"] == "none":
        return "DISABLED_BY_PROTOCOL"
    if "predicted_class" not in predictions.columns:
        return "NOT_RUN_NO_PREDICTED_CLASS"
    return "RUN"


@dataclass(frozen=True)
class Combination:
    """Target-evaluation cells of one combination with every score under audit."""

    scenario_id: str
    method_id: str
    evaluation: RoleData
    # Keys: raw_msp, source, global and, when run, type_specific.
    probability: dict[str, np.ndarray] = field(default_factory=dict)


def _preserves_order(confidence: np.ndarray, probability: np.ndarray) -> bool:
    order = np.argsort(confidence, kind="mergesort")
    return bool(np.all(np.diff(probability[order]) >= 0))


def _platt_parameters(prefix: str, mapping: Any) -> dict[str, float]:
    platt = mapping.platt if isinstance(mapping, GlobalPlatt) else None
    return {
        f"{prefix}_slope": platt.a if platt else np.nan,
        f"{prefix}_intercept": platt.b if platt else np.nan,
    }


def decompose(
    predictions: pd.DataFrame, protocol: Mapping[str, Any]
) -> tuple[pd.DataFrame, list[Combination]]:
    """Fit full mappings and compute losses, Q, M and gains per combination."""
    settings = protocol["mappings"]
    run_types = type_specific_status(predictions, protocol) == "RUN"
    records: list[dict[str, Any]] = []
    combinations: list[Combination] = []
    for (scenario, method), frame in predictions.groupby(
        ["scenario_id", "method_id"], sort=True, observed=True
    ):
        roles = {
            role: RoleData.from_frame(cells)
            for role, cells in frame.groupby("role", sort=False, observed=True)
        }
        source = roles["source_mapping"]
        development = roles["target_development"]
        evaluation = roles["target_evaluation"]
        source_mapping = fit_global(source, settings["source_estimator"])
        names = ("global", "type_specific") if run_types else ("global",)
        target, failures = fit_target_mappings(development, names, protocol)
        for name, error in failures.items():
            raise ValueError(
                f"{scenario}/{method}: full {name} target mapping failed"
            ) from error

        raw = evaluation.confidence
        source_probability = source_mapping.predict(evaluation)
        global_probability = target["global"].predict(evaluation)
        probability = {
            "raw_msp": raw,
            "source": source_probability,
            "global": global_probability,
        }
        correctness, weight = evaluation.correctness, evaluation.weight
        qm = qm_decomposition(
            correctness, global_probability, source_probability, weight
        )
        l_raw, l0 = evaluation.brier(raw), qm["L_B"]
        q, m = qm["Q_B"], qm["M_A_to_B"]
        # Computed from its definition so that L0 = Q + M + R is a real check.
        residual = float(
            2.0
            * np.sum(
                weight
                * (global_probability - correctness)
                * (source_probability - global_probability)
            )
            / np.sum(weight)
        )
        q_cc, own_types, own_weight = np.nan, 0, np.nan
        if run_types:
            mapping = target["type_specific"]
            probability["type_specific"] = mapping.predict(evaluation)
            q_cc = evaluation.brier(probability["type_specific"])
            own_types = len(mapping.platt.fitted_classes)
            own_weight = float(
                np.sum(weight[mapping.has_own_mapping(evaluation)]) / np.sum(weight)
            )
        target_auroc = weighted_auroc(raw, correctness, weight)
        source_evaluation = roles.get("source_evaluation")
        source_auroc = (
            weighted_auroc(
                source_evaluation.confidence,
                source_evaluation.correctness,
                source_evaluation.weight,
            )
            if source_evaluation is not None
            else np.nan
        )
        records.append(
            {
                "scenario_id": str(scenario),
                "method_id": str(method),
                "source_estimator": settings["source_estimator"],
                "target_estimator": settings["target_estimator"],
                "type_specific_estimator": (
                    settings["type_specific_estimator"] if run_types else "none"
                ),
                "source_mapping_donors": len(np.unique(source.donor)),
                "target_development_donors": len(np.unique(development.donor)),
                "target_evaluation_donors": len(np.unique(evaluation.donor)),
                "target_evaluation_cells": len(raw),
                "accuracy": float(np.sum(weight * correctness) / np.sum(weight)),
                "mean_msp": float(np.sum(weight * raw) / np.sum(weight)),
                "source_AUROC": source_auroc,
                "target_AUROC": target_auroc,
                "rank_gap": target_auroc - source_auroc,
                "L_raw": l_raw,
                "L0": l0,
                "Q": q,
                "M": m,
                "R_decomp": residual,
                "decomposition_identity_error": abs(l0 - q - m - residual),
                "material_gap": l0 - q,
                "global_gain": l_raw - q,
                "Q_CC": q_cc,
                "type_specific_gain": l_raw - q_cc,
                "extra_gain": q - q_cc,
                "types_with_own_mapping": own_types,
                "evaluation_weight_with_own_mapping": own_weight,
                "global_mapping_preserves_order": _preserves_order(
                    raw, global_probability
                ),
                **_platt_parameters("source", source_mapping),
                **_platt_parameters("target", target["global"]),
            }
        )
        combinations.append(
            Combination(str(scenario), str(method), evaluation, probability)
        )
    return pd.DataFrame.from_records(records), combinations


def gain_thresholds(
    decomposition: pd.DataFrame, protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Compare each gain with delta separately; NaN gains never exceed it."""
    delta = float(protocol["gain_threshold"]["delta"])
    gains = ["material_gap", "global_gain", "type_specific_gain", "extra_gain"]
    table = decomposition[["scenario_id", "method_id", *gains]].copy()
    table["delta"] = delta
    for gain in gains:
        table[f"{gain}_above_delta"] = table[gain].gt(delta)
    return table


def _donor_multipliers(
    scenario: str, donors: int, protocol: Mapping[str, Any]
) -> np.ndarray:
    """Bootstrap counts per donor, shared by all methods of a scenario."""
    rng = np.random.default_rng(
        [int(protocol["uncertainty"]["seed"]), zlib.crc32(scenario.encode("utf-8"))]
    )
    return rng.multinomial(
        donors,
        np.full(donors, 1.0 / donors),
        size=int(protocol["uncertainty"]["bootstrap_replicates"]),
    ).astype(float)


def _interval(values: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def matched_acceptance(
    combinations: list[Combination], protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Error rate among accepted predictions at equal accepted weight.

    Each score accepts its highest values up to the requested share of evaluation
    weight. A tie group at the boundary is accepted fractionally. Intervals are
    paired donor-bootstrap percentiles of the difference from raw MSP.
    """
    fractions = np.asarray(protocol["matched_acceptance"]["fractions"], float)
    rows: list[dict[str, Any]] = []
    for combination in combinations:
        data = combination.evaluation
        error = 1.0 - data.correctness
        scores = {
            name: score_order(values)
            for name, values in combination.probability.items()
            if name != "source"
        }
        point = {
            name: risk_at_coverage(order, error, data.weight, fractions)
            for name, order in scores.items()
        }
        donors, codes = np.unique(data.donor, return_inverse=True)
        multipliers = _donor_multipliers(
            combination.scenario_id, len(donors), protocol
        )
        replicate = {
            name: np.empty((len(multipliers), len(fractions))) for name in scores
        }
        for index, multiplier in enumerate(multipliers):
            weight = data.weight * multiplier[codes]
            for name, order in scores.items():
                replicate[name][index] = risk_at_coverage(
                    order, error, weight, fractions
                )
        for name, order in scores.items():
            for column, fraction in enumerate(fractions):
                low, high = _interval(
                    replicate[name][:, column] - replicate["raw_msp"][:, column]
                )
                rows.append(
                    {
                        "scenario_id": combination.scenario_id,
                        "method_id": combination.method_id,
                        "score": name,
                        "acceptance": float(fraction),
                        "error_rate": float(point[name][column]),
                        "difference_from_raw_msp": float(
                            point[name][column] - point["raw_msp"][column]
                        ),
                        "q025_difference": low,
                        "q975_difference": high,
                        "cells_with_tied_score": order.n_tied_cells,
                    }
                )
    return pd.DataFrame.from_records(rows)


def bootstrap_endpoints(
    combinations: list[Combination], protocol: Mapping[str, Any]
) -> pd.DataFrame:
    """Paired donor-bootstrap intervals for the losses and their differences."""
    rows: list[dict[str, Any]] = []
    for combination in combinations:
        data, probability = combination.evaluation, combination.probability
        per_cell = {
            "L_raw": (data.correctness - probability["raw_msp"]) ** 2,
            "L0": (data.correctness - probability["source"]) ** 2,
            "Q": (data.correctness - probability["global"]) ** 2,
            "M": (probability["global"] - probability["source"]) ** 2,
        }
        if "type_specific" in probability:
            per_cell["Q_CC"] = (data.correctness - probability["type_specific"]) ** 2
        donors, codes = np.unique(data.donor, return_inverse=True)
        multipliers = _donor_multipliers(
            combination.scenario_id, len(donors), protocol
        )
        total = multipliers @ np.bincount(codes, weights=data.weight)
        values = {
            name: multipliers @ np.bincount(codes, weights=data.weight * loss) / total
            for name, loss in per_cell.items()
        }
        values["R_decomp"] = values["L0"] - values["Q"] - values["M"]
        values["material_gap"] = values["L0"] - values["Q"]
        values["global_gain"] = values["L_raw"] - values["Q"]
        if "Q_CC" in values:
            values["type_specific_gain"] = values["L_raw"] - values["Q_CC"]
            values["extra_gain"] = values["Q"] - values["Q_CC"]
        for name, sample in values.items():
            low, high = _interval(sample)
            rows.append(
                {
                    "scenario_id": combination.scenario_id,
                    "method_id": combination.method_id,
                    "endpoint": name,
                    "replicates": len(sample),
                    "median": float(np.median(sample)),
                    "q025": low,
                    "q975": high,
                }
            )
    return pd.DataFrame.from_records(rows)
