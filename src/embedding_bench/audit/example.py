"""Small deterministic public example with no project or model assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .protocol import default_protocol


def example_protocol() -> dict[str, Any]:
    protocol = default_protocol()
    protocol["recovery"]["donor_budgets"] = [2, 4]
    protocol["recovery"]["permutations"] = 20
    protocol["uncertainty"]["bootstrap_replicates"] = 50
    return protocol


def example_predictions() -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    role_donors = {
        "source_mapping": 8,
        "source_evaluation": 3,
        "target_development": 8,
        "target_evaluation": 6,
    }
    role_prefix = {
        "source_mapping": "sm",
        "source_evaluation": "se",
        "target_development": "td",
        "target_evaluation": "te",
    }
    for method, target_curve in (
        ("MappingDriftModel", "shifted"),
        ("StableModel", "stable"),
    ):
        for role, donor_count in role_donors.items():
            for donor_index in range(donor_count):
                donor = f"{role_prefix[role]}_{donor_index:02d}"
                scores = np.linspace(0.08, 0.96, 24)
                if target_curve == "stable":
                    correctness = scores >= 0.55
                elif role.startswith("source"):
                    correctness = scores >= 0.72
                else:
                    correctness = scores >= 0.35
                for cell_index, (score, outcome) in enumerate(
                    zip(scores, correctness, strict=True)
                ):
                    records.append(
                        {
                            "scenario_id": "SyntheticDeployment",
                            "method_id": method,
                            "cell_id": f"{role}_{donor_index}_{cell_index}",
                            "donor_id": donor,
                            "role": role,
                            "confidence": float(score),
                            "correctness": int(outcome),
                        }
                    )
    return pd.DataFrame.from_records(records)


def write_example_inputs(directory: str | Path) -> dict[str, Path]:
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    predictions = root / "predictions.csv"
    protocol = root / "protocol.yaml"
    example_predictions().to_csv(predictions, index=False)
    protocol.write_text(
        yaml.safe_dump(example_protocol(), sort_keys=False), encoding="utf-8"
    )
    readme = root / "README.md"
    readme.write_text(
        "# Minimal EmbeddingBench audit\n\n"
        "This synthetic example contains one mapping-drift pair and one stable pair.\n\n"
        "```bash\n"
        "embedding-bench audit run --predictions predictions.csv "
        "--protocol protocol.yaml --out results\n"
        "```\n",
        encoding="utf-8",
    )
    return {"predictions": predictions, "protocol": protocol, "readme": readme}
