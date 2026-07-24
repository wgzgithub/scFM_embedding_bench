from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from embedding_bench.audit.pipeline import (
    apply_material_gap_gate,
    decompose_reliability,
)
from embedding_bench.audit.recovery import (
    deterministic_donor_order,
    recovery_boundaries,
    summarize_recovery,
)
from embedding_bench.estimands.decomposition import qm_decomposition


def test_example_has_mapping_drift_and_below_gate(validated, protocol):
    decomposition, _ = decompose_reliability(validated, protocol)
    gate = apply_material_gap_gate(decomposition, protocol).set_index("method_id")
    assert gate.loc["MappingDriftModel", "gate_status"] == "MATERIAL_HEADROOM_POSITIVE"
    assert gate.loc["StableModel", "gate_status"] == "NO_MATERIAL_GAP_TO_RECOVER"


def test_decomposition_identity_retains_residual(validated, protocol):
    decomposition, _ = decompose_reliability(validated, protocol)
    identity = (
        decomposition.L0
        - decomposition.Q
        - decomposition.M
        - decomposition.R_decomp
    )
    assert identity.abs().max() < 1e-12
    assert np.isfinite(decomposition.R_decomp).all()


def test_perfect_transport_has_zero_mapping_component():
    y = np.array([0, 0, 1, 1], dtype=float)
    mapping = np.array([0.1, 0.2, 0.8, 0.9])
    result = qm_decomposition(y, mapping, mapping, np.ones(4))
    assert result["M_A_to_B"] == pytest.approx(0.0)
    assert result["R_decomp"] == pytest.approx(0.0)


def test_information_loss_can_exist_without_mapping_drift():
    y = np.array([0, 1, 0, 1], dtype=float)
    mapping = np.full(4, 0.5)
    result = qm_decomposition(y, mapping, mapping, np.ones(4))
    assert result["Q_B"] > 0
    assert result["M_A_to_B"] == pytest.approx(0.0)


def test_joint_failure_has_positive_q_and_m():
    y = np.array([0, 1, 0, 1], dtype=float)
    target = np.array([0.2, 0.8, 0.2, 0.8])
    source = np.array([0.8, 0.2, 0.8, 0.2])
    result = qm_decomposition(y, target, source, np.ones(4))
    assert result["Q_B"] > 0
    assert result["M_A_to_B"] > 0


def test_gate_is_strict_at_delta(protocol):
    frame = pd.DataFrame(
        {
            "scenario_id": ["s", "s"],
            "method_id": ["equal", "above"],
            "L0": [0.105, 0.1050000001],
            "L_star": [0.1, 0.1],
            "material_gap": [0.005, 0.0050000001],
        }
    )
    gate = apply_material_gap_gate(frame, protocol).set_index("method_id")
    assert gate.loc["equal", "gate_status"] == "NO_MATERIAL_GAP_TO_RECOVER"
    assert gate.loc["above", "gate_status"] == "MATERIAL_HEADROOM_POSITIVE"


def test_donor_permutations_are_deterministic_and_method_independent():
    donors = ["d3", "d1", "d2", "d4"]
    first = deterministic_donor_order(
        donors,
        protocol_version="1.0.0",
        scenario_id="site",
        replicate_id=4,
        seed=7,
    )
    second = deterministic_donor_order(
        list(reversed(donors)),
        protocol_version="1.0.0",
        scenario_id="site",
        replicate_id=4,
        seed=7,
    )
    assert first == second
    assert sorted(first) == sorted(donors)


def test_recovery_fraction_is_not_clipped():
    raw = pd.DataFrame(
        [
            {
                "scenario_id": "s",
                "method_id": "m",
                "estimator_id": "PRIMARY_SPLINE",
                "budget": 5,
                "fit_status": "PASS",
                "L_b": 0.2,
                "absolute_improvement": -0.1,
                "recovery_fraction": -2.0,
                "better_than_L0": False,
                "harm_relative_to_L0": True,
                "n_cells_fit": 10,
            },
            {
                "scenario_id": "s",
                "method_id": "m",
                "estimator_id": "PRIMARY_SPLINE",
                "budget": 5,
                "fit_status": "PASS",
                "L_b": 0.01,
                "absolute_improvement": 0.09,
                "recovery_fraction": 1.8,
                "better_than_L0": True,
                "harm_relative_to_L0": False,
                "n_cells_fit": 10,
            },
        ]
    )
    summary = summarize_recovery(raw)
    assert summary.q025_recovery_fraction.iloc[0] < 0
    assert summary.q975_recovery_fraction.iloc[0] > 1


def test_sustained_boundary_requires_all_later_budgets():
    summary = pd.DataFrame(
        {
            "scenario_id": ["s"] * 3,
            "method_id": ["m"] * 3,
            "estimator_id": ["PRIMARY_SPLINE"] * 3,
            "budget": [5, 10, 20],
            "q025_absolute_improvement": [0.1, -0.1, 0.1],
            "q975_absolute_improvement": [0.2, 0.1, 0.2],
            "median_recovery_fraction": [0.5, 0.5, 0.5],
            "p_better_than_L0": [1.0, 1.0, 1.0],
            "finite_fraction": [1.0, 1.0, 1.0],
        }
    )
    boundary = recovery_boundaries(summary).iloc[0]
    assert boundary.minimum_boundary_budget == 5
    assert boundary.minimum_sustained_boundary_budget == 20
