from __future__ import annotations

import json
from pathlib import Path

from matplotlib import font_manager
import pandas as pd
import pytest
import yaml

from embedding_bench.study.reporting import render_academic_report
from embedding_bench.study.runner import (
    add_method,
    initialize_study,
    list_methods,
    remove_method,
    run_study,
    validate_study,
    validate_study_run,
)


EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples/minimal_audit/predictions.csv"
)


def _inputs(tmp_path: Path) -> dict[str, Path]:
    frame = pd.read_csv(EXAMPLE)
    outputs = {}
    for method, group in frame.groupby("method_id", sort=False):
        path = tmp_path / f"{method}.csv"
        group.to_csv(path, index=False)
        outputs[method] = path
    third = frame.loc[frame["method_id"].eq("Stable")].copy()
    third = third.drop(columns=["method_id"])
    third_path = tmp_path / "ThirdModel.csv"
    third.to_csv(third_path, index=False)
    outputs["ThirdModel"] = third_path
    return outputs


def _study(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    root = initialize_study(
        tmp_path / "study", project_id="test_study", title="Test study"
    )
    protocol_path = root / "protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text())
    protocol["recovery"]["donor_counts"] = [2]
    protocol["recovery"]["orderings"] = 2
    protocol["uncertainty"]["bootstrap_replicates"] = 5
    protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False))
    return root, _inputs(tmp_path)


def test_add_remove_and_reactivate_method(tmp_path: Path) -> None:
    root, inputs = _study(tmp_path)
    add_method(
        root,
        method_id="GlobalDrift",
        display_name="Mapping drift",
        predictions=inputs["GlobalDrift"],
    )
    add_method(
        root,
        method_id="Stable",
        display_name="Stable",
        kind="baseline",
        predictions=inputs["Stable"],
    )
    assert validate_study(root)["method_count"] == 2
    retained = remove_method(root, "Stable")
    assert retained.is_file()
    assert validate_study(root)["method_count"] == 1
    add_method(
        root,
        method_id="Stable",
        display_name="Stable",
        kind="baseline",
        predictions=inputs["Stable"],
    )
    assert [item["method_id"] for item in list_methods(root)] == [
        "GlobalDrift",
        "Stable",
    ]


def test_dynamic_three_method_run_writes_important_tables(tmp_path: Path) -> None:
    root, inputs = _study(tmp_path)
    for method in ["GlobalDrift", "Stable", "ThirdModel"]:
        add_method(root, method_id=method, predictions=inputs[method])
    run = run_study(root, render_figures=False)
    validation = validate_study_run(run)
    assert validation["status"] == "PASS"
    assert validation["method_count"] == 3
    assert validation["pair_count"] == 3
    pair = pd.read_csv(run / "tables/pair_summary.csv")
    method = pd.read_csv(run / "tables/method_summary.csv")
    scenario = pd.read_csv(run / "tables/scenario_summary.csv")
    assert len(pair) == 3
    assert {"accuracy", "global_gain", "extra_gain", "Q_CC"}.issubset(pair)
    assert pair["Q_CC"].notna().all()
    acceptance = pd.read_csv(run / "tables/matched_acceptance.csv")
    assert set(acceptance.score) == {"raw_msp", "global", "type_specific"}
    assert len(acceptance) == 3 * 5 * 3
    boundaries = pd.read_csv(run / "tables/recovery_summary.csv")
    assert set(boundaries.mapping) == {"global", "type_specific"}
    assert len(boundaries) == 3 * 2 * 4
    assert len(method) == 3
    assert len(scenario) == 1
    assert set(pair["method_id"]) == {
        "GlobalDrift",
        "Stable",
        "ThirdModel",
    }


def test_dynamic_renderer_uses_registered_method_count(tmp_path: Path) -> None:
    try:
        font_manager.findfont(
            font_manager.FontProperties(family="Arial", weight="bold"),
            fallback_to_default=False,
        )
    except ValueError:
        pytest.skip("Arial is unavailable in this test environment")
    root, inputs = _study(tmp_path)
    for method in ["GlobalDrift", "Stable", "ThirdModel"]:
        add_method(root, method_id=method, predictions=inputs[method])
    run = run_study(root, render_figures=False)
    pair = pd.read_csv(run / "tables/pair_summary.csv")
    recovery = pd.read_csv(run / "tables/recovery_summary.csv")
    manifest = render_academic_report(
        pair,
        recovery,
        tmp_path / "figures",
        method_order=("GlobalDrift", "Stable", "ThirdModel"),
        scenario_order=("SyntheticDeployment",),
    )
    assert manifest["method_count"] == 3
    assert manifest["scenario_count"] == 1
    assert {path.name for path in (tmp_path / "figures").glob("*.png")} == {
        "main.png",
        "panel_A.png",
        "panel_B.png",
        "panel_C.png",
    }
    assert not list((tmp_path / "figures").glob("*.svg"))
    assert json.loads(
        (tmp_path / "figures/figure_manifest.json").read_text()
    )["dynamic_method_set"]


def test_version_one_study_keeps_spline_outputs(tmp_path: Path) -> None:
    from embedding_bench.audit.protocol import default_protocol

    root, inputs = _study(tmp_path)
    legacy = default_protocol("1.0.0")
    legacy["recovery"].update(donor_budgets=[2], permutations=2)
    legacy["uncertainty"]["bootstrap_replicates"] = 5
    (root / "protocol.yaml").write_text(yaml.safe_dump(legacy), encoding="utf-8")
    add_method(root, method_id="Stable", predictions=inputs["Stable"])
    run = run_study(root, render_figures=False)
    assert validate_study_run(run)["status"] == "PASS"
    assert (run / "audit/material_gap_gate.csv").is_file()
    assert not (run / "tables/matched_acceptance.csv").exists()
