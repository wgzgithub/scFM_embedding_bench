from __future__ import annotations

import pytest

from embedding_bench.audit.example import example_predictions, example_protocol
from embedding_bench.audit.input_schema import validate_prediction_table


@pytest.fixture()
def protocol():
    return example_protocol()


@pytest.fixture()
def predictions():
    return example_predictions()


@pytest.fixture()
def validated(predictions):
    return validate_prediction_table(predictions).frame
