"""Synthetic tests of protocol 2.0.0."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from embedding_bench.audit import (
    compare_matched_acceptance,
    decompose_reliability,
    run_audit,
)
from embedding_bench.audit import endpoints_v2, recovery_v2
from embedding_bench.audit.example import write_example_inputs
from embedding_bench.audit.input_schema import (
    PredictionValidationError,
    validate_prediction_table,
)
from embedding_bench.audit.outputs import validate_run_directory
from embedding_bench.audit.protocol import (
    ProtocolError,
    default_protocol,
    load_protocol,
    protocol_sha256,
)
from embedding_bench.calibration.class_conditional import fit_platt, logit_clip
from embedding_bench.audit.cli import main


# ---- protocol and input


def test_default_is_global_platt_and_spline_protocol_is_unchanged():
    default = load_protocol(None)
    assert default["protocol_version"] == "2.0.0"
    assert default["mappings"]["source_estimator"] == "global_platt"
    assert default["mappings"]["target_estimator"] == "global_platt"
    assert default["mappings"]["type_specific_minimum_cells"] == 20
    old = load_protocol({"protocol_version": "1.0.0"})
    assert protocol_sha256(old) == V1_DEFAULT_SHA256


V1_DEFAULT_SHA256 = "cc57df3cc9ea9675666f5768b52ab0a95226f4a3febc9e0a1da28704e0dd981c"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"recovery": {"permutations": 5}}, "unknown field recovery.permutations"),
        ({"mappings": {"source_estimator": "isotonic"}}, "source_estimator"),
        ({"recovery": {"comparator": "source"}}, "comparator"),
        ({"recovery": {"criterion": {"fraction_quantile": 0.5}}}, "criterion is fixed"),
        ({"matched_acceptance": {"fractions": [0.0, 0.5]}}, "fractions"),
        ({"uncertainty": {"unit": "cell"}}, "cell bootstrap"),
        ({"protocol_version": "3.0.0"}, "unsupported protocol_version"),
    ],
)
def test_invalid_protocols_are_rejected(change, message):
    with pytest.raises(ProtocolError, match=message):
        load_protocol(change)


def test_predicted_class_is_optional_and_checked(platt_predictions):
    without = platt_predictions.drop(columns="predicted_class")
    report = validate_prediction_table(without).report
    assert report["predicted_class_available"] is False
    missing = platt_predictions.copy()
    missing.loc[missing.index[0], "predicted_class"] = None
    with pytest.raises(PredictionValidationError, match="predicted_class"):
        validate_prediction_table(missing)
    label_only = without.assign(true_label="A")
    with pytest.raises(PredictionValidationError, match="requires predicted_class"):
        validate_prediction_table(label_only)


def test_weighting_modes(platt_predictions):
    with pytest.raises(PredictionValidationError, match="analysis_weight is missing"):
        validate_prediction_table(platt_predictions, weighting="provided")
    weighted = platt_predictions.assign(
        analysis_weight=np.arange(1, len(platt_predictions) + 1)
    )
    equal = validate_prediction_table(platt_predictions).frame.analysis_weight
    ignored = validate_prediction_table(weighted, weighting="donor_equal")
    assert np.array_equal(ignored.frame.analysis_weight, equal)
    used = validate_prediction_table(weighted)
    assert used.report["weighting"] == "provided_normalized_within_role"
    assert not np.allclose(used.frame.analysis_weight, equal)


# ---- losses and gains


def test_endpoints_match_direct_calculation(platt_validated, platt_protocol):
    table = decompose_reliability(platt_validated, platt_protocol).set_index("method_id")
    cells = platt_validated.loc[platt_validated.method_id.eq("TypeDrift")]
    role = {name: frame for name, frame in cells.groupby("role")}
    evaluation = role["target_evaluation"]
    y, w = evaluation.correctness.to_numpy(float), evaluation.analysis_weight.to_numpy()
    z = logit_clip(evaluation.confidence)

    def fit(frame):
        return fit_platt(
            logit_clip(frame.confidence), frame.correctness, frame.analysis_weight
        )

    source = fit(role["source_mapping"]).predict(z)
    target = fit(role["target_development"]).predict(z)
    by_type = np.empty(len(y))
    for name, frame in role["target_development"].groupby("predicted_class"):
        mask = evaluation.predicted_class.eq(name).to_numpy()
        by_type[mask] = fit(frame).predict(z[mask])

    def brier(probability):
        return np.sum(w * (y - probability) ** 2)

    row = table.loc["TypeDrift"]
    expected = {
        "L_raw": brier(evaluation.confidence.to_numpy()),
        "L0": brier(source),
        "Q": brier(target),
        "M": np.sum(w * (target - source) ** 2),
        "Q_CC": brier(by_type),
    }
    for name, value in expected.items():
        assert row[name] == pytest.approx(value, abs=1e-12), name
    assert row.L0 == pytest.approx(row.Q + row.M + row.R_decomp, abs=1e-12)
    assert row.material_gap == pytest.approx(row.L0 - row.Q, abs=1e-15)
    assert row.global_gain == pytest.approx(row.L_raw - row.Q, abs=1e-15)
    assert row.extra_gain == pytest.approx(row.Q - row.Q_CC, abs=1e-15)
    assert row.type_specific_gain == pytest.approx(row.L_raw - row.Q_CC, abs=1e-15)


def test_example_separates_global_and_type_specific_failures(
    platt_validated, platt_protocol
):
    table = decompose_reliability(platt_validated, platt_protocol).set_index("method_id")
    above = table[["global_gain", "extra_gain"]] > 0.005
    assert above.loc["GlobalDrift"].tolist() == [True, False]
    assert above.loc["TypeDrift"].tolist() == [True, True]
    assert above.loc["Stable"].tolist() == [False, False]
    assert table.extra_gain["TypeDrift"] > 5 * table.global_gain["TypeDrift"]


def test_evaluation_labels_do_not_affect_fits(platt_validated, platt_protocol):
    flipped = platt_validated.copy()
    evaluation = flipped.role.eq("target_evaluation")
    flipped.loc[evaluation, "correctness"] = 1 - flipped.loc[evaluation, "correctness"]
    before, first = endpoints_v2.decompose(platt_validated, platt_protocol)
    after, second = endpoints_v2.decompose(flipped, platt_protocol)
    assert not np.allclose(before.Q, after.Q)
    for left, right in zip(first, second, strict=True):
        for name in left.probability:
            assert np.array_equal(left.probability[name], right.probability[name])


def test_small_or_single_outcome_types_use_the_global_mapping(
    platt_predictions, platt_protocol
):
    frame = platt_predictions.loc[platt_predictions.method_id.eq("TypeDrift")].copy()
    development = frame.index[frame.role.eq("target_development")]
    evaluation = frame.index[frame.role.eq("target_evaluation")]
    # 19 labeled cells with both outcomes, and 40 cells that are all correct.
    frame.loc[development[:19], "predicted_class"] = "TooFew"
    frame.loc[development[:19], "correctness"] = [0, 1] * 9 + [0]
    frame.loc[development[20:60], "predicted_class"] = "OneOutcome"
    frame.loc[development[20:60], "correctness"] = 1
    frame.loc[evaluation[:5], "predicted_class"] = "TooFew"
    frame.loc[evaluation[5:10], "predicted_class"] = "OneOutcome"
    frame.loc[evaluation[10:15], "predicted_class"] = "NeverSeen"
    validated = validate_prediction_table(frame).frame
    table, (combination,) = endpoints_v2.decompose(validated, platt_protocol)
    probability = combination.probability
    fallback = np.isin(
        combination.evaluation.predicted_class, ["TooFew", "OneOutcome", "NeverSeen"]
    )
    assert fallback.sum() == 15
    assert np.array_equal(
        probability["type_specific"][fallback], probability["global"][fallback]
    )
    assert not np.isclose(
        probability["type_specific"][~fallback], probability["global"][~fallback]
    ).all()
    assert table.types_with_own_mapping.item() == 2
    platt_protocol["mappings"]["type_specific_minimum_cells"] = 19
    table, _ = endpoints_v2.decompose(validated, platt_protocol)
    assert table.types_with_own_mapping.item() == 3


# ---- order and matched acceptance


def test_global_platt_preserves_msp_order_and_error_rates(
    platt_predictions, platt_protocol
):
    # Rounding adds ties, including at the acceptance boundary.
    tied = platt_predictions.assign(confidence=platt_predictions.confidence.round(1))
    for frame in (platt_predictions, tied):
        validated = validate_prediction_table(frame).frame
        table, combinations = endpoints_v2.decompose(validated, platt_protocol)
        assert table.global_mapping_preserves_order.all()
        assert (table.target_slope > 0).all() and (table.source_slope > 0).all()
        for combination in combinations:
            order = np.argsort(combination.probability["raw_msp"], kind="stable")
            assert (np.diff(combination.probability["global"][order]) >= 0).all()
        acceptance = endpoints_v2.matched_acceptance(combinations, platt_protocol)
        rates = acceptance.pivot(
            index=["method_id", "acceptance"], columns="score", values="error_rate"
        )
        assert len(rates) == 3 * 5
        np.testing.assert_allclose(rates["global"], rates["raw_msp"], atol=1e-12)


def _hand_combination(score, error, weight, donor):
    confidence = np.asarray(score, float)
    data = endpoints_v2.RoleData(
        confidence=confidence,
        logit=logit_clip(confidence),
        correctness=1.0 - np.asarray(error, float),
        weight=np.asarray(weight, float),
        donor=np.asarray(donor),
        predicted_class=None,
    )
    return endpoints_v2.Combination("s", "m", data, {"raw_msp": confidence})


def test_ties_at_the_boundary_are_accepted_fractionally(platt_protocol):
    combination = _hand_combination(
        score=[0.9, 0.5, 0.5, 0.1],
        error=[0, 1, 0, 1],
        weight=[0.25] * 4,
        donor=["a", "a", "b", "b"],
    )
    platt_protocol["matched_acceptance"]["fractions"] = [0.25, 0.5, 0.75, 1.0]
    table = endpoints_v2.matched_acceptance([combination], platt_protocol)
    # At 50%, half of the tied pair is accepted, so half of its one error counts.
    assert table.error_rate.tolist() == pytest.approx([0.0, 0.25, 1 / 3, 0.5])
    assert table.cells_with_tied_score.eq(2).all()


def test_type_specific_recalibration_lowers_error_at_equal_acceptance(
    platt_validated, platt_protocol
):
    table = compare_matched_acceptance(platt_validated, platt_protocol)
    row = table.loc[
        table.method_id.eq("TypeDrift")
        & table.score.eq("type_specific")
        & table.acceptance.eq(0.8)
    ].iloc[0]
    assert row.difference_from_raw_msp < 0
    assert row.q975_difference < 0


def test_bootstrap_resamples_whole_donors(platt_protocol):
    # Every cell of a donor has the same loss, so with two donors only three
    # resampled means exist. A cell bootstrap would produce many more values.
    combination = _hand_combination(
        score=[1.0] * 20, error=[0] * 10 + [1] * 10,
        weight=[0.05] * 20, donor=["a"] * 10 + ["b"] * 10,
    )
    draws = endpoints_v2._donor_multipliers("s", 2, platt_protocol)
    codes = np.unique(combination.evaluation.donor, return_inverse=True)[1]
    loss = 1.0 - combination.evaluation.correctness
    means = {float(np.average(loss, weights=draw[codes])) for draw in draws}
    assert means == {0.0, 0.5, 1.0}


# ---- finite-donor recovery


@pytest.fixture()
def recovery_run(platt_validated, platt_protocol):
    decomposition, _ = endpoints_v2.decompose(platt_validated, platt_protocol)
    return decomposition, recovery_v2.run_recovery(
        platt_validated, decomposition, platt_protocol
    )


def test_each_mapping_is_measured_against_its_own_full_gain(recovery_run):
    decomposition, (raw, _, boundaries, failures) = recovery_run
    assert failures.empty
    metrics = decomposition.set_index("method_id")
    for (method, mapping), group in raw.groupby(["method_id", "mapping"]):
        loss = {"global": "Q", "type_specific": "Q_CC"}[mapping]
        row = metrics.loc[method]
        np.testing.assert_allclose(group.gain, row.L_raw - group.L_k, atol=1e-15)
        np.testing.assert_allclose(
            group.recovered_fraction, group.gain / (row.L_raw - row[loss]), rtol=1e-12
        )
    stable = boundaries.loc[boundaries.method_id.eq("Stable")]
    assert stable.status.eq("NO_GAIN_ABOVE_THRESHOLD").all()
    assert not raw.method_id.eq("Stable").any()


def test_all_development_donors_reproduce_the_full_mappings(
    platt_validated, platt_protocol
):
    decomposition, _ = endpoints_v2.decompose(platt_validated, platt_protocol)
    data = platt_validated.loc[platt_validated.method_id.eq("TypeDrift")]
    metrics = decomposition.set_index("method_id", drop=False).loc["TypeDrift"]
    platt_protocol["recovery"]["orderings"] = 2
    rows = pd.DataFrame(
        recovery_v2._combination_replicates(
            data, ["global", "type_specific"], [12], metrics, platt_protocol
        )
    )
    np.testing.assert_allclose(rows.recovered_fraction, 1.0, rtol=1e-12)


def test_strict_criterion_and_sustained_minimum(recovery_run):
    _, (raw, summary, boundaries, _) = recovery_run
    for (method, mapping), group in raw.groupby(["method_id", "mapping"]):
        for target in (0.25, 0.5, 0.75, 0.9):
            met = {
                count: np.quantile(cells.gain, 0.025) > 0
                and np.quantile(cells.recovered_fraction, 0.20) >= target
                for count, cells in group.groupby("donor_count")
            }
            sustained = [k for k in met if all(met[j] for j in met if j >= k)]
            row = boundaries.loc[
                boundaries.method_id.eq(method)
                & boundaries.mapping.eq(mapping)
                & boundaries.target_fraction.eq(target)
            ].iloc[0]
            if sustained:
                assert (row.status, row.minimum_donors) == ("REACHED", min(sustained))
            else:
                assert row.status == "NOT_REACHED" and pd.isna(row.minimum_donors)
    assert summary.n_valid.eq(summary.n_orderings).all()


def test_criterion_uses_the_20th_percentile_not_the_median():
    fraction = np.r_[np.full(30, 0.3), np.full(70, 0.9)]
    raw = pd.DataFrame(
        {
            "scenario_id": "s",
            "method_id": "m",
            "mapping": "global",
            "donor_count": 5,
            "n_cells_fit": 10,
            "types_with_own_mapping": 0,
            "fit_status": "PASS",
            "gain": fraction * 0.1,
            "recovered_fraction": fraction,
        }
    )
    summary = recovery_v2.summarize_recovery(raw, [0.25, 0.5]).iloc[0]
    assert summary.median_recovered_fraction == pytest.approx(0.9)
    assert bool(summary.criterion_met_25) and not bool(summary.criterion_met_50)


def test_a_later_failure_resets_the_minimum(
    platt_validated, platt_protocol, monkeypatch
):
    decomposition, _ = endpoints_v2.decompose(platt_validated, platt_protocol)
    original = recovery_v2.summarize_recovery

    def fails_at_four(raw, targets):
        summary = original(raw, targets)
        for name in summary.filter(like="criterion_met_"):
            summary[name] = summary.donor_count.ne(4)
        return summary

    monkeypatch.setattr(recovery_v2, "summarize_recovery", fails_at_four)
    boundaries = recovery_v2.run_recovery(
        platt_validated, decomposition, platt_protocol
    )[2]
    reached = boundaries.loc[boundaries.status.eq("REACHED")]
    assert len(reached) and reached.minimum_donors.eq(8).all()


def test_counts_at_or_above_the_available_donors_are_not_tested(
    platt_validated, platt_protocol
):
    decomposition, _ = endpoints_v2.decompose(platt_validated, platt_protocol)
    platt_protocol["recovery"]["orderings"] = 3
    platt_protocol["recovery"]["donor_counts"] = [2, 12, 30]
    raw, _, boundaries, _ = recovery_v2.run_recovery(
        platt_validated, decomposition, platt_protocol
    )
    assert set(raw.donor_count) == {2}
    assert set(boundaries.largest_tested_count.dropna()) == {2}
    platt_protocol["recovery"]["donor_counts"] = [12]
    raw, _, boundaries, _ = recovery_v2.run_recovery(
        platt_validated, decomposition, platt_protocol
    )
    assert raw.empty
    assert boundaries.status.isin(
        ["NO_TESTABLE_DONOR_COUNT", "NO_GAIN_ABOVE_THRESHOLD"]
    ).all()


def test_failed_fits_are_retained(platt_validated, platt_protocol, monkeypatch):
    decomposition, _ = endpoints_v2.decompose(platt_validated, platt_protocol)

    def fail(*args, **kwargs):
        raise RuntimeError("TEST_FAILURE")

    monkeypatch.setattr(endpoints_v2, "fit_class_conditional_platt", fail)
    raw, summary, boundaries, failures = recovery_v2.run_recovery(
        platt_validated, decomposition, platt_protocol
    )
    by_type = raw.mapping.eq("type_specific")
    assert raw.loc[by_type, "fit_status"].eq("FIT_FAILED").all()
    assert raw.loc[~by_type, "fit_status"].eq("PASS").all()
    assert len(failures) == by_type.sum()
    assert failures.failure.str.contains("TEST_FAILURE").all()
    assert summary.loc[summary.mapping.eq("type_specific"), "n_valid"].eq(0).all()
    status = boundaries.loc[boundaries.mapping.eq("type_specific"), "status"]
    assert set(status) == {"NOT_REACHED", "NO_GAIN_ABOVE_THRESHOLD"}


# ---- options and complete runs


def test_natural_cubic_spline_remains_selectable(validated, protocol, platt_protocol):
    submitted = decompose_reliability(validated, protocol)
    platt_protocol["mappings"]["source_estimator"] = "natural_cubic_spline"
    platt_protocol["mappings"]["target_estimator"] = "natural_cubic_spline"
    selected = decompose_reliability(validated, load_protocol(platt_protocol))
    for name in ("L0", "Q", "M", "material_gap"):
        np.testing.assert_allclose(selected[name], submitted[name], atol=1e-15)
    assert selected.target_slope.isna().all()


def test_run_without_predicted_types(platt_predictions, platt_protocol, tmp_path):
    result = run_audit(
        platt_predictions.drop(columns="predicted_class"), platt_protocol, tmp_path / "run"
    )
    assert result.status == "PASS"
    assert result.validation["type_specific_recalibration"] == "NOT_RUN_NO_PREDICTED_CLASS"
    assert result.decomposition.Q_CC.isna().all()
    assert set(result.matched_acceptance.score) == {"raw_msp", "global"}
    skipped = result.recovery_boundaries.loc[
        result.recovery_boundaries.mapping.eq("type_specific")
    ]
    assert skipped.status.eq("NOT_RUN_NO_PREDICTED_CLASS").all()
    assert validate_run_directory(result.output_dir)["status"] == "PASS"


def test_run_is_reproducible_and_checksummed(platt_predictions, platt_protocol, tmp_path):
    first = run_audit(platt_predictions, platt_protocol, tmp_path / "first")
    second = run_audit(platt_predictions, platt_protocol, tmp_path / "second")
    manifests = [
        json.loads((run.output_dir / "run_manifest.json").read_text())
        for run in (first, second)
    ]
    for name, checksum in manifests[0]["output_checksums"].items():
        if name != "protocol_freeze_receipt.json":  # holds a timestamp
            assert manifests[1]["output_checksums"][name] == checksum, name
    assert manifests[0]["protocol_version"] == "2.0.0"
    # Two methods with a gain, two mappings, three donor counts, 50 orderings.
    assert manifests[0]["requested_fits"] == 2 * 2 * 3 * 50
    assert manifests[0]["failed_fits"] == 0
    assert first.validation["target_evaluation_labels_used_for_fit"] is False
    (first.output_dir / "matched_acceptance.csv").unlink()
    with pytest.raises(ValueError, match="matched_acceptance"):
        validate_run_directory(first.output_dir)


def test_cli_uses_the_default_protocol_when_none_is_given(
    platt_predictions, tmp_path, capsys
):
    path = tmp_path / "predictions.csv"
    platt_predictions.to_csv(path, index=False)
    assert main(["audit", "validate-input", "--predictions", str(path)]) == 0
    capsys.readouterr()
    assert main(["audit", "freeze-protocol", "--out", str(tmp_path / "frozen")]) == 0
    frozen = yaml.safe_load((tmp_path / "frozen/resolved_protocol.yaml").read_text())
    assert frozen == default_protocol()


def test_committed_example_matches_the_packaged_one(tmp_path):
    committed = Path(__file__).parents[2] / "examples/minimal_audit"
    if not committed.is_dir():
        pytest.skip("source checkout only")
    for name, path in write_example_inputs(tmp_path / "example").items():
        assert (committed / path.name).read_text() == path.read_text(), name
