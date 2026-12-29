"""Finite-donor recovery of protocol 2.0.0, measured against raw MSP.

Each target mapping is refitted on the first k donors of random orderings of the
target-development donors. Its gain is ``L_raw - L_k`` and its recovered fraction
divides that gain by the mapping's own gain with all target-development donors.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from embedding_bench.audit.endpoints_v2 import (
    RoleData,
    fit_target_mappings,
    type_specific_status,
)
from embedding_bench.audit.recovery import deterministic_donor_order, donor_set_hash
from embedding_bench.estimands.recovery_criteria import (
    criterion_passes,
    sustained_boundary,
)


FULL_LOSS = {"global": "Q", "type_specific": "Q_CC"}
FULL_GAIN = {"global": "global_gain", "type_specific": "type_specific_gain"}
KEYS = ["scenario_id", "method_id", "mapping"]
RAW_COLUMNS = [
    *KEYS,
    "donor_count",
    "ordering_id",
    "donor_set_hash",
    "n_cells_fit",
    "types_with_own_mapping",
    "fit_status",
    "failure",
    "L_raw",
    "full_loss",
    "L_k",
    "gain",
    "recovered_fraction",
    "evaluation_labels_used_for_fit",
]
SUMMARY_COLUMNS = [
    *KEYS,
    "donor_count",
    "n_orderings",
    "n_valid",
    "median_cells_fit",
    "median_types_with_own_mapping",
    "q025_gain",
    "median_gain",
    "probability_gain_above_zero",
    "q20_recovered_fraction",
    "median_recovered_fraction",
]
BOUNDARY_COLUMNS = [
    *KEYS,
    "full_gain",
    "target_fraction",
    "minimum_donors",
    "largest_tested_count",
    "status",
]
FAILURE_COLUMNS = [*KEYS, "donor_count", "ordering_id", "failure"]


def _criterion_column(target: float) -> str:
    return f"criterion_met_{100 * target:g}"


def _combination_replicates(
    frame: pd.DataFrame,
    names: list[str],
    counts: list[int],
    metrics: pd.Series,
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    recovery = protocol["recovery"]
    development = RoleData.from_frame(frame.loc[frame.role.eq("target_development")])
    evaluation = RoleData.from_frame(frame.loc[frame.role.eq("target_evaluation")])
    donors, codes = np.unique(development.donor, return_inverse=True)
    cells_of = {donor: np.flatnonzero(codes == i) for i, donor in enumerate(donors)}
    l_raw = float(metrics.L_raw)

    # Orderings often share small donor sets, and a set determines its fit.
    cache: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}

    def fit(selected: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        if selected in cache:
            return cache[selected]
        cells = np.sort(np.concatenate([cells_of[donor] for donor in selected]))
        fitted, failures = fit_target_mappings(development.take(cells), names, protocol)
        result = {}
        for name in names:
            loss, failure, own_types = np.nan, "", 0
            if name in fitted:
                loss = evaluation.brier(fitted[name].predict(evaluation))
                if name == "type_specific":
                    own_types = len(fitted[name].platt.fitted_classes)
                if not np.isfinite(loss):
                    failure = "NONFINITE_PREDICTION"
            else:
                failure = f"{type(failures[name]).__name__}:{failures[name]}"
            result[name] = {
                "donor_set_hash": donor_set_hash(list(selected)),
                "n_cells_fit": len(cells),
                "types_with_own_mapping": own_types,
                "fit_status": "FIT_FAILED" if failure else "PASS",
                "failure": failure,
                "L_k": loss,
            }
        cache[selected] = result
        return result

    records = []
    for ordering_id in range(int(recovery["orderings"])):
        order = deterministic_donor_order(
            donors.tolist(),
            protocol_version=str(protocol["protocol_version"]),
            scenario_id=str(metrics.scenario_id),
            replicate_id=ordering_id,
            seed=int(recovery["seed"]),
        )
        for count in counts:
            result = fit(tuple(sorted(order[:count])))
            for name in names:
                gain = l_raw - result[name]["L_k"]
                records.append(
                    {
                        "scenario_id": metrics.scenario_id,
                        "method_id": metrics.method_id,
                        "mapping": name,
                        "donor_count": count,
                        "ordering_id": ordering_id,
                        "L_raw": l_raw,
                        "full_loss": float(metrics[FULL_LOSS[name]]),
                        "gain": gain,
                        "recovered_fraction": gain / float(metrics[FULL_GAIN[name]]),
                        "evaluation_labels_used_for_fit": False,
                        **result[name],
                    }
                )
    return records


def summarize_recovery(raw: pd.DataFrame, targets: list[float]) -> pd.DataFrame:
    """Percentiles over valid fits and the strict criterion at each donor count."""
    columns = [*SUMMARY_COLUMNS, *map(_criterion_column, targets)]
    records = []
    for key, group in raw.groupby([*KEYS, "donor_count"], sort=True, observed=True):
        valid = group.loc[group.fit_status.eq("PASS")]
        gain = valid.gain.to_numpy(float)
        fraction = valid.recovered_fraction.to_numpy(float)

        def quantile(values: np.ndarray, probability: float) -> float:
            return float(np.quantile(values, probability)) if len(values) else np.nan

        records.append(
            {
                **dict(zip([*KEYS, "donor_count"], key, strict=True)),
                "n_orderings": len(group),
                "n_valid": len(valid),
                "median_cells_fit": float(group.n_cells_fit.median()),
                "median_types_with_own_mapping": float(
                    group.types_with_own_mapping.median()
                ),
                "q025_gain": quantile(gain, 0.025),
                "median_gain": quantile(gain, 0.5),
                "probability_gain_above_zero": (
                    float(np.mean(gain > 0)) if len(gain) else np.nan
                ),
                "q20_recovered_fraction": quantile(fraction, 0.2),
                "median_recovered_fraction": quantile(fraction, 0.5),
                **{
                    _criterion_column(target): criterion_passes(
                        gain, fraction, target, "S"
                    )
                    for target in targets
                },
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def run_recovery(
    predictions: pd.DataFrame,
    decomposition: pd.DataFrame,
    protocol: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return replicates, per-count summary, minimum donor counts and failures.

    A mapping enters recovery when its own full gain over raw MSP exceeds delta.
    Only counts below the number of target-development donors are tested, because
    at the full number every ordering reproduces the full mapping.
    """
    recovery = protocol["recovery"]
    delta = float(protocol["gain_threshold"]["delta"])
    targets = [float(value) for value in recovery["target_fractions"]]
    type_status = type_specific_status(predictions, protocol)
    records: list[dict[str, Any]] = []
    # (combination and mapping, full gain, tested counts, status when not run)
    plan: list[tuple[tuple[str, str, str], float, list[int], str]] = []
    for metrics in decomposition.itertuples(index=False):
        metrics = pd.Series(metrics._asdict())
        frame = predictions.loc[
            predictions.scenario_id.eq(metrics.scenario_id)
            & predictions.method_id.eq(metrics.method_id)
        ]
        counts = [
            int(count)
            for count in recovery["donor_counts"]
            if int(count) < int(metrics.target_development_donors)
        ]
        names = []
        for name in recovery["mappings"]:
            gain = float(metrics[FULL_GAIN[name]])
            if name == "type_specific" and type_status != "RUN":
                status = type_status
            elif not gain > delta:
                status = "NO_GAIN_ABOVE_THRESHOLD"
            elif not counts:
                status = "NO_TESTABLE_DONOR_COUNT"
            else:
                status = ""
                names.append(name)
            key = (metrics.scenario_id, metrics.method_id, name)
            plan.append((key, gain, [] if status else counts, status))
        if names:
            records += _combination_replicates(frame, names, counts, metrics, protocol)

    raw = pd.DataFrame.from_records(records, columns=RAW_COLUMNS)
    summary = summarize_recovery(raw, targets)
    by_key = dict(tuple(summary.groupby(KEYS, observed=True)))
    boundaries = []
    for key, gain, counts, status in plan:
        for target in targets:
            minimum = None
            if not status:
                table = by_key[key]
                minimum = sustained_boundary(
                    dict(zip(table.donor_count, table[_criterion_column(target)]))
                )
            boundaries.append(
                {
                    **dict(zip(KEYS, key, strict=True)),
                    "full_gain": gain,
                    "target_fraction": target,
                    "minimum_donors": minimum,
                    "largest_tested_count": max(counts) if counts else None,
                    "status": status
                    or ("REACHED" if minimum is not None else "NOT_REACHED"),
                }
            )
    boundary_table = pd.DataFrame.from_records(boundaries, columns=BOUNDARY_COLUMNS)
    for column in ("minimum_donors", "largest_tested_count"):
        boundary_table[column] = boundary_table[column].astype("Int64")
    failures = raw.loc[raw.fit_status.eq("FIT_FAILED"), FAILURE_COLUMNS]
    return raw, summary, boundary_table, failures.reset_index(drop=True)
