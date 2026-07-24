"""Focused software tests for the Phase 4 synthetic statistical core."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from embedding_bench.calibration.correctness_histogram import HistogramPriorError, fit_histogram, histogram_bin_index, histogram_edges_from_source
from embedding_bench.calibration.correctness_spline import fit_spline, weighted_quantile
from embedding_bench.calibration.monotone_logistic import EPSILON, fit_monotone_logistic, logit_clipped
from embedding_bench.manifests import canonical_sha256, content_run_id
from embedding_bench.estimands.brier import brier_transport, weighted_brier
from embedding_bench.estimands.decomposition import qm_decomposition
from embedding_bench.estimands.rank import rank_endpoints, weighted_aurc
from embedding_bench.estimands.selective import coverage_and_risk, source_coverage_threshold
from embedding_bench.folds.audit import validate_fold_manifest
from embedding_bench.folds.inner import make_inner_folds
from embedding_bench.folds.outer import make_outer_folds
from embedding_bench.probes.prediction import probabilities_to_predictions
from embedding_bench.probes.tuning import select_regularization
from embedding_bench.reporting.schemas import validate_output_frame
from embedding_bench.sampling.stratified import SamplingContractError, deterministic_stratified_sample
from embedding_bench.sampling.weights import add_analysis_weights, validate_weight_sums
from embedding_bench.synthetic.contracts import FROZEN_CLASSES, SyntheticFixtureContract, SyntheticScopeError, require_synthetic_profile
from embedding_bench.synthetic.generators import generate_embedding_fixture, generate_score_fixture, synthetic_donors
from embedding_bench.synthetic.truth import population_truth
from embedding_bench.uncertainty.bootstrap import BootstrapUnitError, paired_donor_bootstrap
from embedding_bench.uncertainty.influence import leave_one_donor_out
from embedding_bench.validation.leakage import audit_learned_objects
from embedding_bench.validation.numerical import monotone_invariance
from embedding_bench.validation.readiness import evaluate_readiness


@pytest.fixture()
def sampled_scores() -> pd.DataFrame:
    fixture = generate_score_fixture("perfect_transport", SyntheticFixtureContract(population_cells_per_stratum=12))
    sampled, _ = deterministic_stratified_sample(fixture, 8, 20260714)
    return add_analysis_weights(sampled, FROZEN_CLASSES)


def test_world_population_quadrants_and_identity() -> None:
    expected = {
        "perfect_transport": "low_Q_low_M",
        "mapping_drift_only": "low_Q_high_M",
        "information_loss_only": "high_Q_low_M",
        "joint_failure": "high_Q_high_M",
    }
    for world, quadrant in expected.items():
        truth = population_truth(world)
        assert truth["expected_quadrant"] == quadrant
        assert abs(float(truth["population_decomposition_residual"])) < 1e-12


def test_deterministic_sampling_cap_and_inclusion(sampled_scores: pd.DataFrame) -> None:
    source = generate_score_fixture("perfect_transport", SyntheticFixtureContract(population_cells_per_stratum=12))
    first, manifest = deterministic_stratified_sample(source, 8, 20260714)
    second, _ = deterministic_stratified_sample(source, 8, 20260714)
    assert first.cell_id.tolist() == second.cell_id.tolist()
    assert set(manifest.sampled_count) == {8}
    assert set(manifest.inclusion_probability) == {8 / 12}
    assert sampled_scores.cell_id.is_unique


def test_sampling_requires_traceability() -> None:
    frame = pd.DataFrame({"cell_id": ["x"], "donor": ["d"], "tissue": ["source"], "label": ["T"]})
    with pytest.raises(SamplingContractError):
        deterministic_stratified_sample(frame, 1, 1)


def test_primary_and_standardized_weight_sums(sampled_scores: pd.DataFrame) -> None:
    audit = validate_weight_sums(sampled_scores)
    assert max(audit.values()) < 1e-10


def test_outer_inner_fold_contracts() -> None:
    donors = synthetic_donors(19)
    chemistry = {donor: "c3" if index % 2 else "c5" for index, donor in enumerate(donors)}
    outer = make_outer_folds(donors, chemistry, 20260714)
    inner = pd.concat([
        make_inner_folds([donor for donor in donors if donor not in set(outer.loc[outer.outer_fold.eq(fold), "donor"])], chemistry, fold, 20260714)
        for fold in range(1, 5)
    ], ignore_index=True)
    assert validate_fold_manifest(inner, outer)["outer_fold_sizes"] == {1: 5, 2: 5, 3: 5, 4: 4}


def test_monotone_calibrator_is_strict_positive_and_clips() -> None:
    score = np.array([0.0, 0.1, 0.6, 1.0])
    correctness = np.array([0, 0, 1, 1])
    calibrator, info = fit_monotone_logistic(score, correctness, np.ones(4), "msp")
    assert calibrator.a >= EPSILON
    assert np.isfinite(logit_clipped(score)).all()
    assert info["objective"] == "brier"


def test_spline_knots_and_prediction_are_finite() -> None:
    score = np.linspace(0.1, 0.9, 60)
    y = (score > 0.5).astype(int)
    model = fit_spline(score, y, np.ones_like(score))
    assert len(model.knots["internal"]) == 3
    assert np.isfinite(model.predict(np.array([0.2, 0.5, 0.8]))).all()
    quantiles = weighted_quantile(score, np.ones_like(score), np.array([0.01, 0.99]))
    assert quantiles[0] < quantiles[1]


def test_histogram_v101_prior_posterior_and_donor_equal() -> None:
    edges = np.array([-np.inf, 0.2, 0.4, 0.6, 0.8, np.inf])
    score = np.array([0.1, 0.1, 0.1])
    correct = np.array([1, 0, 0])
    fitted = fit_histogram(score, correct, np.array(["d1", "d1", "d2"]), edges, domain="source")
    assert fitted.probabilities[0] == pytest.approx((0.5 + 1 / 3) / 2)
    assert fitted.donor_counts[0] == 2
    assert fitted.cell_counts[0] == 3
    assert fitted.correct_counts[0] == 1
    assert fitted.bin_summary.loc[fitted.bin_summary.bin.eq(0), "prior_alpha"].iloc[0] == 1.0
    with pytest.raises(HistogramPriorError):
        fit_histogram(score, correct, np.array(["d1", "d1", "d2"]), edges, 2.0, 2.0)


def test_histogram_ties_out_of_range_and_empty_bins() -> None:
    edges = np.array([-np.inf, 0.2, 0.4, 0.6, 0.8, np.inf])
    assert histogram_bin_index(np.array([-5.0, 0.2, 0.4, 0.6, 0.8, 5.0]), edges).tolist() == [0, 0, 1, 2, 3, 4]
    fitted = fit_histogram(np.array([-5.0, 0.1]), np.array([1, 0]), np.array(["d1", "d1"]), edges, domain="target")
    assert not fitted.all_bins_estimable
    assert np.isnan(fitted.predict(np.array([0.5]))[0])


def test_histogram_prior_is_frozen() -> None:
    score = np.linspace(0.0, 1.0, 20)
    edges = histogram_edges_from_source(score, np.ones(20), weighted_quantile)
    with pytest.raises(HistogramPriorError):
        fit_histogram(score, (score > 0.5).astype(int), np.array(["d"] * 20), edges, None, None)
    fitted = fit_histogram(score, (score > 0.5).astype(int), np.array(["d"] * 20), edges)
    assert len(fitted.probabilities) == 5


def test_histogram_prior_is_part_of_content_address() -> None:
    base = {"protocol_version": "phase3-statistical-protocol-1.0.1", "histogram_prior": {"alpha": 1.0, "beta": 1.0}, "histogram_prior_sha256": canonical_sha256({"alpha": 1.0, "beta": 1.0})}
    changed = {**base, "histogram_prior": {"alpha": 2.0, "beta": 2.0}, "histogram_prior_sha256": canonical_sha256({"alpha": 2.0, "beta": 2.0})}
    assert content_run_id(base, ["input"], "commit") != content_run_id(changed, ["input"], "commit")


def test_readiness_gate_requires_three_estimator_agreement(sampled_scores: pd.DataFrame) -> None:
    records = sampled_scores.copy()
    records["msp"] = records.score
    fold_by_donor = {donor: (index % 4) + 1 for index, donor in enumerate(sorted(records.donor.unique()))}
    records["outer_fold"] = records.donor.map(fold_by_donor)
    qm = {name: {"quadrant": "low_Q_low_M", "relative_abs_residual": 0.01} for name in ("spline", "isotonic", "histogram")}
    result = evaluate_readiness(records, qm, 1.0, pd.DataFrame(), histogram_available=True, histogram_support={"all_bins_estimable": True})
    checks = {check["check_id"]: check for check in result["checks"]}
    assert checks["histogram_prior_frozen"]["status"] == "PASS"
    assert checks["estimator_quadrant_agreement"]["status"] == "PASS"


def test_raw_rank_monotone_invariance() -> None:
    score = np.linspace(0.1, 0.9, 40)
    correctness = (score > 0.55).astype(int)
    assert monotone_invariance(score, correctness, np.ones(40))["status"] == "PASS"


def test_rank_and_perfect_aurc_reference() -> None:
    score = np.array([0.9, 0.8, 0.2, 0.1])
    correctness = np.array([1, 1, 0, 0])
    endpoint = rank_endpoints(score, correctness, np.ones(4))
    assert endpoint["auroc"] == pytest.approx(1.0)
    assert endpoint["excess_aurc"] == pytest.approx(0.0)
    assert weighted_aurc(score, correctness, np.ones(4)) >= 0


def test_brier_qm_identity_known_mapping() -> None:
    probability = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    values = qm_decomposition(y, probability, probability, np.ones(4))
    assert values["M_A_to_B"] == pytest.approx(0.0)
    assert values["R_decomp"] == pytest.approx(0.0)
    transport = brier_transport(y, probability, probability, y, probability, probability, np.ones(4), np.ones(4))
    assert transport["Gap_B"] == pytest.approx(0.0)
    assert weighted_brier(y, probability, np.ones(4)) >= 0


def test_selective_threshold_includes_ties() -> None:
    score = np.array([0.9, 0.8, 0.8, 0.1])
    y = np.array([1, 1, 0, 0])
    tau = source_coverage_threshold(score, np.ones(4), 0.5)
    pair = coverage_and_risk(score, y, np.ones(4), tau)
    assert tau == 0.8
    assert pair["coverage"] == pytest.approx(0.75)
    assert "risk" in pair and "coverage" in pair


def test_paired_donor_bootstrap_and_cell_rejection(sampled_scores: pd.DataFrame) -> None:
    records = sampled_scores.copy()
    records["g_A"] = records.score
    records["source_isotonic"] = records.score
    records["target_isotonic"] = records.score
    records["m_B_spline"] = records.score
    def endpoint(frame: pd.DataFrame, weight: str) -> dict[str, float]:
        return {"mean": float(np.average(frame.correctness, weights=frame[weight]))}
    result = paired_donor_bootstrap(records, endpoint, 10, 2)
    assert len(result) == 10
    with pytest.raises(BootstrapUnitError):
        paired_donor_bootstrap(records, endpoint, 1, 2, unit="cell")


def test_lodo_reports_each_donor(sampled_scores: pd.DataFrame) -> None:
    def endpoint(frame: pd.DataFrame, weight: str) -> dict[str, float]:
        return {"mean": float(np.average(frame.correctness, weights=frame[weight]))}
    result = leave_one_donor_out(sampled_scores, endpoint)
    assert result.donor.nunique() == 19
    assert "absolute_change" in result


def test_leakage_audit_hard_fails_outer_and_target_labels() -> None:
    outer = pd.DataFrame({"donor": ["d1", "d1"], "tissue": ["source", "target"], "outer_fold": [1, 1]})
    bad = pd.DataFrame([{"object_kind": "source_calibrator", "outer_fold": 1, "training_donors": "d1", "training_tissues": "target", "target_labels_used": True}])
    audit = audit_learned_objects(bad, outer)
    assert audit["status"] == "FAIL"
    assert audit["failure_count"] >= 2


def test_probability_contract_and_output_schema() -> None:
    frame = pd.DataFrame({"label": ["T"], "probability_0": [0.8], "probability_1": [0.05], "probability_2": [0.05], "probability_3": [0.05], "probability_4": [0.05]})
    prediction = probabilities_to_predictions(frame, FROZEN_CLASSES)
    assert prediction.msp.iloc[0] == pytest.approx(0.8)
    required = prediction.assign(synthetic_world="w", cell_id="x", donor="d", tissue="source", primary_weight=1.0, standardized_weight=1.0, outer_fold=1, inner_lineage="i", probe_config_id="p", score_creation_version="v")
    validate_output_frame(required, "oof_predictions")


def test_no_real_data_guard() -> None:
    require_synthetic_profile("synthetic-test", [])
    with pytest.raises(SyntheticScopeError):
        require_synthetic_profile("synthetic-test", ["data/processed/gse299043_phase3b/cell_index.parquet"])
    with pytest.raises(SyntheticScopeError):
        require_synthetic_profile("pilot", [])


def test_regularization_tie_uses_smaller_c() -> None:
    selected, means = select_regularization({0.01: [0.4], 0.1: [0.4], 1.0: [0.5]})
    assert selected == 0.01
    assert means[0.1] == pytest.approx(0.4)


def test_artificial_embedding_fixture_has_only_synthetic_ids() -> None:
    frame = generate_embedding_fixture(SyntheticFixtureContract(population_cells_per_stratum=2))
    assert frame.donor.str.startswith("SYN_").all()
    assert any(column.startswith("embedding_") for column in frame.columns)
