import numpy as np

from embedding_bench.calibration.weighted_ridge_logistic import (
    ESTIMATORS,
    estimator_features,
    fit_weighted_ridge_logistic,
    monotonicity_diagnostic,
)


def test_all_candidate_estimators_use_finite_fixed_features_and_deterministic_core():
    p = np.linspace(0.01, 0.99, 80)
    y = (p > 0.5).astype(int)
    w = np.linspace(0.5, 1.5, 80)
    for estimator in ESTIMATORS:
        assert np.isfinite(estimator_features(estimator, p)).all()
        first, first_info = fit_weighted_ridge_logistic(estimator, p, y, w)
        second, second_info = fit_weighted_ridge_logistic(estimator, p, y, w)
        assert first_info["fit_status"] == "PASS"
        assert second_info["fit_status"] == "PASS"
        assert np.array_equal(first.predict(p), second.predict(p))
        assert np.isfinite(first.predict(p)).all()


def test_single_class_uses_prespecified_jeffreys_fallback():
    p = np.array([0.2, 0.5, 0.9])
    mapping, info = fit_weighted_ridge_logistic("PLATT_LOGIT_RIDGE_C1", p, np.ones(3, dtype=int), np.array([1.0, 2.0, 3.0]))
    assert info["fit_status"] == "DEGENERATE_SINGLE_CLASS_FALLBACK"
    # The frozen contract normalizes fit weights to n_fit_cells before the
    # Jeffreys fallback, so the weighted total here is three.
    assert np.allclose(mapping.predict(p), (3.0 + 0.5) / (3.0 + 1.0))
    assert monotonicity_diagnostic(mapping)["mapping_monotone_nondecreasing"]


def test_warm_start_preserves_the_same_fixed_lbfgs_estimator_solution():
    p = np.linspace(0.02, 0.98, 120)
    y = (p + 0.08 * np.sin(np.arange(len(p))) > 0.52).astype(int)
    w = np.linspace(0.7, 1.3, len(p))
    first, _ = fit_weighted_ridge_logistic("PLATT_LOGIT_RIDGE_C1", p, y, w)
    cold, _ = fit_weighted_ridge_logistic("PLATT_LOGIT_RIDGE_C1", p[::-1], y[::-1], w[::-1])
    warm, _ = fit_weighted_ridge_logistic("PLATT_LOGIT_RIDGE_C1", p[::-1], y[::-1], w[::-1], warm_start_from=first)
    assert np.allclose(cold.predict(p), warm.predict(p), rtol=0.0, atol=1e-9)
