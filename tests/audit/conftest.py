from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from embedding_bench.audit.example import example_predictions, example_protocol
from embedding_bench.audit.input_schema import validate_prediction_table
from embedding_bench.audit.protocol import default_protocol


def _spline_predictions() -> pd.DataFrame:
    """Deterministic input of the protocol 1.0.0 tests: one drift, one stable method."""
    records = []
    role_donors = {
        "source_mapping": 8,
        "source_evaluation": 3,
        "target_development": 8,
        "target_evaluation": 6,
    }
    for method, target_cut in (("MappingDriftModel", 0.35), ("StableModel", 0.55)):
        for role, donor_count in role_donors.items():
            if method == "StableModel":
                cut = 0.55
            else:
                cut = 0.72 if role.startswith("source") else target_cut
            for donor_index in range(donor_count):
                for cell_index, score in enumerate(np.linspace(0.08, 0.96, 24)):
                    records.append(
                        {
                            "scenario_id": "SyntheticDeployment",
                            "method_id": method,
                            "cell_id": f"{role}_{donor_index}_{cell_index}",
                            "donor_id": f"{role}_{donor_index:02d}",
                            "role": role,
                            "confidence": float(score),
                            "correctness": int(score >= cut),
                        }
                    )
    return pd.DataFrame.from_records(records)


@pytest.fixture()
def protocol():
    """Protocol 1.0.0 with small settings."""
    protocol = default_protocol("1.0.0")
    protocol["recovery"]["donor_budgets"] = [2, 4]
    protocol["recovery"]["permutations"] = 20
    protocol["uncertainty"]["bootstrap_replicates"] = 50
    return protocol


@pytest.fixture()
def predictions():
    return _spline_predictions()


@pytest.fixture()
def validated(predictions):
    return validate_prediction_table(predictions).frame


@pytest.fixture()
def platt_protocol():
    """Protocol 2.0.0 with the small settings of the packaged example."""
    return example_protocol()


@pytest.fixture()
def platt_predictions():
    return example_predictions()


@pytest.fixture()
def platt_validated(platt_predictions):
    return validate_prediction_table(platt_predictions).frame
