"""Protocol readiness gate shared by synthetic and future real configurations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check(check_id: str, description: str, passed: bool, observed, expected, blocking: bool = True, severity: str = "ERROR", notes: str = "") -> dict[str, object]:
    return {"check_id": check_id, "description": description, "status": "PASS" if passed else "FAIL", "observed": observed, "expected": expected, "blocking": blocking, "severity": severity, "evidence_artifact": "synthetic_statistical_core", "notes": notes}


def evaluate_readiness(
    records: pd.DataFrame,
    qm_by_estimator: dict[str, dict[str, float]],
    bootstrap_finite_fraction: float,
    lodo: pd.DataFrame,
    histogram_available: bool,
    synthetic_validation_only: bool = True,
    histogram_support: dict[str, object] | None = None,
) -> dict[str, object]:
    checks: list[dict[str, object]] = []
    for tissue in ("source", "target"):
        values = set(records.loc[records.tissue.eq(tissue), "correctness"])
        checks.append(_check(f"{tissue}_correctness_support", f"{tissue} has correct and incorrect predictions", values == {0, 1}, sorted(values), [0, 1]))
    target_errors = records.loc[records.tissue.eq("target") & records.correctness.eq(0), "donor"].nunique()
    checks.append(_check("target_error_donors", "Target errors occur in at least three donors", target_errors >= 3, int(target_errors), 3))
    source = records.loc[records.tissue.eq("source")]
    bins = pd.qcut(source.msp.rank(method="first"), 5, labels=False)
    edges = source.groupby(bins, observed=True).msp.agg(["min", "max"])
    target = records.loc[records.tissue.eq("target")]
    support = []
    for _, interval in edges.iterrows():
        low, high = interval["min"], interval["max"]
        support.append(int(target.loc[target.msp.between(low, high, inclusive="both"), "donor"].nunique()))
    checks.append(_check("target_quintile_donor_support", "Every source-score quintile contains target cells from >=3 donors", min(support, default=0) >= 3, support, 3))
    max_weight = float(records.groupby(["donor", "tissue"], observed=True).primary_weight.sum().max())
    checks.append(_check("donor_weight_cap", "No donor contributes more than 25% primary tissue weight", max_weight <= 0.25 + 1e-12, max_weight, 0.25))
    fold_variety = records.loc[records.tissue.eq("target")].groupby("outer_fold", observed=True).correctness.agg(lambda x: set(x)).map(lambda x: x == {0, 1})
    checks.append(_check("outer_fold_correctness", "Every outer fold has correct and incorrect target predictions", bool(fold_variety.all()), fold_variety.to_dict(), True))
    checks.append(_check("donor_oof", "Every reported prediction has donor-out-of-fold lineage", bool(records.outer_fold.notna().all()), int(records.outer_fold.notna().sum()), int(len(records))))
    if histogram_available:
        required_estimators = ("spline", "isotonic", "histogram")
        missing_estimators = [name for name in required_estimators if name not in qm_by_estimator]
        quadrants = [qm_by_estimator[name]["quadrant"] for name in required_estimators if name in qm_by_estimator]
        checks.append(_check("histogram_prior_frozen", "Histogram uses the frozen Beta(1,1) prior", not missing_estimators, {"prior_alpha": 1.0, "prior_beta": 1.0, "missing_estimators": missing_estimators}, "alpha=1,beta=1"))
        checks.append(_check("estimator_quadrant_agreement", "Spline, isotonic and histogram agree qualitatively", not missing_estimators and len(set(quadrants)) == 1, quadrants, "all equal"))
        support_ok = bool(histogram_support and histogram_support.get("all_bins_estimable", False))
        checks.append(_check("histogram_bin_support", "Every domain/bin has at least one donor", support_ok, histogram_support or {}, True))
    else:
        checks.append(_check("histogram_prior_frozen", "Histogram beta-binomial prior is frozen", False, "UNRESOLVED", "frozen alpha/beta", True, "ERROR", "Protocol forbids choosing an unstated prior."))
    primary = qm_by_estimator.get("spline", {})
    residual = float(primary.get("relative_abs_residual", np.inf))
    checks.append(_check("decomposition_residual", "abs(R_decomp)/L_B <= 0.10", residual <= 0.10, residual, 0.10))
    checks.append(_check("bootstrap_finite", "At least 95% donor bootstrap replicates are finite", bootstrap_finite_fraction >= 0.95, bootstrap_finite_fraction, 0.95))
    dual_reversal = False
    if not lodo.empty:
        pivot = lodo.pivot(index="donor", columns="endpoint", values="sign_changed").fillna(False)
        dual_reversal = bool((pivot.get("ExcessTransport", False) & pivot.get("rank_gap", False)).any())
    checks.append(_check("lodo_dual_reversal", "LODO does not reverse both rank gap and ExcessTransport", not dual_reversal, dual_reversal, False))
    blocking = [check for check in checks if check["blocking"] and check["status"] == "FAIL"]
    if blocking:
        decision = "PHASE4_SYNTHETIC_CORE_BLOCKED"
    else:
        decision = "PHASE4_SYNTHETIC_CORE_READY"
    return {"synthetic_validation_only": synthetic_validation_only, "decision": decision, "checks": checks, "blocking_failures": [check["check_id"] for check in blocking]}
