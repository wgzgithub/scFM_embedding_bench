from __future__ import annotations

import json

import pandas as pd
import pytest

from embedding_bench.audit import run_audit
from embedding_bench.audit.outputs import validate_run_directory
from embedding_bench.audit.pipeline import apply_material_gap_gate, decompose_reliability
from embedding_bench.audit.recovery import run_finite_donor_recovery
from embedding_bench.audit.cli import main


def test_api_end_to_end(predictions, protocol, tmp_path):
    result = run_audit(predictions, protocol, tmp_path / "api_run")
    assert result.status == "PASS"
    assert len(result.decomposition) == 2
    assert validate_run_directory(result.output_dir)["status"] == "PASS"
    manifest = json.loads((result.output_dir / "run_manifest.json").read_text())
    assert manifest["requested_fits"] == 1 * 2 * 2 * 20
    assert manifest["failed_fits"] == 0


def test_no_positive_pair_finishes_cleanly(predictions, protocol, tmp_path):
    stable = predictions.loc[predictions.method_id.eq("StableModel")].copy()
    result = run_audit(stable, protocol, tmp_path / "stable_run")
    assert result.validation["recovery_readiness"] == "NO_MATERIAL_GAP_TO_RECOVER"
    raw = pd.read_parquet(result.output_dir / "finite_donor_recovery.parquet")
    assert raw.empty
    assert (result.output_dir / "fit_failure_registry.csv").is_file()


def test_fit_failure_is_retained(
    validated, protocol, monkeypatch
):
    decomposition, _ = decompose_reliability(validated, protocol)
    gate = apply_material_gap_gate(decomposition, protocol)

    def fail(*args, **kwargs):
        return None, {"fit_status": "FIT_FAILED", "warning_code": "TEST_FAILURE"}

    monkeypatch.setattr("embedding_bench.audit.recovery._fit_mapping", fail)
    raw, summary, boundaries, failures = run_finite_donor_recovery(
        validated, decomposition, gate, protocol
    )
    assert len(raw) == 80
    assert raw.fit_status.eq("FIT_FAILED").all()
    assert len(failures) == 80
    assert failures.warning_code.eq("TEST_FAILURE").all()
    assert summary.finite_fraction.eq(0).all()
    assert boundaries.status.str.startswith("NOT_REACHED").all()


def test_cli_and_api_produce_same_decomposition(predictions, protocol, tmp_path):
    predictions_path = tmp_path / "predictions.csv"
    protocol_path = tmp_path / "protocol.yaml"
    predictions.to_csv(predictions_path, index=False)
    import yaml

    protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False))
    api = run_audit(predictions_path, protocol_path, tmp_path / "api")
    code = main(
        [
            "audit",
            "run",
            "--predictions",
            str(predictions_path),
            "--protocol",
            str(protocol_path),
            "--out",
            str(tmp_path / "cli"),
        ]
    )
    assert code == 0
    cli = pd.read_csv(tmp_path / "cli/decomposition.csv")
    pd.testing.assert_frame_equal(
        api.decomposition.reset_index(drop=True),
        cli.reset_index(drop=True),
        check_dtype=False,
    )


def test_cli_example_and_validation(tmp_path):
    output = tmp_path / "example"
    assert main(["audit", "example", "--out", str(output)]) == 0
    assert main(["audit", "validate-run", str(output)]) == 0


def test_protocol_sha_mismatch_does_not_create_run(
    predictions, protocol, tmp_path
):
    with pytest.raises(ValueError, match="mismatch"):
        run_audit(
            predictions,
            protocol,
            tmp_path / "bad",
            protocol_sha256="0" * 64,
        )
    assert not (tmp_path / "bad").exists()


def test_evaluation_labels_never_used_for_fit(predictions, protocol, tmp_path):
    result = run_audit(predictions, protocol, tmp_path / "run")
    raw = pd.read_parquet(result.output_dir / "finite_donor_recovery.parquet")
    assert raw.evaluation_labels_used_for_fit.eq(False).all()
    assert result.validation["target_evaluation_labels_used_for_fit"] is False
