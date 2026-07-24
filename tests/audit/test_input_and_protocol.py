from __future__ import annotations

import json

import pandas as pd
import pytest

from embedding_bench.audit.input_schema import (
    PredictionValidationError,
    validate_prediction_table,
)
from embedding_bench.audit.protocol import (
    ProtocolError,
    freeze_protocol,
    load_protocol,
    protocol_sha256,
    verify_protocol_hash,
)


def test_donor_equal_weights_sum_to_one(validated):
    sums = validated.groupby(["scenario_id", "method_id", "role"]).analysis_weight.sum()
    assert (sums - 1.0).abs().max() < 1e-12
    donor = (
        validated.groupby(["scenario_id", "method_id", "role", "donor_id"])
        .analysis_weight.sum()
    )
    assert donor.groupby(level=[0, 1, 2]).nunique().eq(1).all()


def test_csv_and_parquet_are_identical(predictions, tmp_path):
    csv = tmp_path / "predictions.csv"
    parquet = tmp_path / "predictions.parquet"
    predictions.to_csv(csv, index=False)
    predictions.to_parquet(parquet, index=False)
    left = validate_prediction_table(csv).frame
    right = validate_prediction_table(parquet).frame
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_correctness_and_labels_must_agree(predictions):
    bad = predictions.copy()
    bad["true_label"] = "A"
    bad["predicted_class"] = "A"
    bad.loc[bad.index[0], "predicted_class"] = "B"
    with pytest.raises(PredictionValidationError, match="conflicts"):
        validate_prediction_table(bad)


def test_target_donor_leakage_fails(predictions):
    bad = predictions.copy()
    development = bad.index[bad.role.eq("target_development")][0]
    evaluation_donor = bad.loc[bad.role.eq("target_evaluation"), "donor_id"].iloc[0]
    bad.loc[development, "donor_id"] = evaluation_donor
    with pytest.raises(PredictionValidationError, match="leakage"):
        validate_prediction_table(bad)


def test_duplicate_cell_key_fails(predictions):
    bad = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(PredictionValidationError, match="must be unique"):
        validate_prediction_table(bad)


def test_confidence_outside_unit_interval_fails(predictions):
    bad = predictions.copy()
    bad.loc[bad.index[0], "confidence"] = 1.1
    with pytest.raises(PredictionValidationError, match="within"):
        validate_prediction_table(bad)


def test_cell_bootstrap_is_rejected(protocol):
    bad = {**protocol, "uncertainty": {**protocol["uncertainty"], "unit": "cell"}}
    with pytest.raises(ProtocolError, match="cell bootstrap"):
        load_protocol(bad)


def test_protocol_freeze_precedes_execution(protocol, tmp_path):
    frozen = freeze_protocol(protocol, tmp_path / "frozen")
    receipt = json.loads(
        (tmp_path / "frozen/protocol_freeze_receipt.json").read_text()
    )
    assert receipt["execution_started"] is False
    assert receipt["metrics_computed_before_freeze"] is False
    assert frozen["protocol_sha256"] == protocol_sha256(frozen["protocol"])


def test_protocol_sha_mismatch_fails(protocol):
    with pytest.raises(ProtocolError, match="mismatch"):
        verify_protocol_hash(protocol, "0" * 64)
