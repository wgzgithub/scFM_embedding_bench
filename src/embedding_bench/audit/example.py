"""Small deterministic public example with no project or model assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .protocol import default_protocol


ROLE_DONORS = {
    "source_mapping": 8,
    "source_evaluation": 4,
    "target_development": 12,
    "target_evaluation": 8,
}
CELLS_PER_DONOR = 30
# Shift on the logit scale between confidence and the probability of being
# correct in the target, by predicted type. The source has no shift.
TARGET_SHIFT = {
    "GlobalDrift": {"TypeA": -1.5, "TypeB": -1.5},
    "TypeDrift": {"TypeA": 2.0, "TypeB": -2.0},
    "Stable": {"TypeA": 0.0, "TypeB": 0.0},
}


def example_protocol() -> dict[str, Any]:
    """Default protocol with fewer donor counts, orderings and replicates."""
    protocol = default_protocol()
    protocol["recovery"]["donor_counts"] = [2, 4, 8]
    protocol["recovery"]["orderings"] = 50
    protocol["uncertainty"]["bootstrap_replicates"] = 200
    return protocol


def example_predictions() -> pd.DataFrame:
    """Three methods: overconfident overall, opposite errors by type, unchanged."""
    rng = np.random.default_rng(20261223)
    frames = []
    for method, shifts in TARGET_SHIFT.items():
        for role, donors in ROLE_DONORS.items():
            size = donors * CELLS_PER_DONOR
            logit = rng.normal(1.0, 1.5, size)
            predicted = rng.choice(["TypeA", "TypeB"], size)
            shift = np.zeros(size)
            if role.startswith("target"):
                shift = np.vectorize(shifts.get)(predicted)
            probability = 1.0 / (1.0 + np.exp(-(logit + shift)))
            donor = np.repeat(np.arange(donors), CELLS_PER_DONOR)
            frames.append(
                pd.DataFrame(
                    {
                        "scenario_id": "SyntheticDeployment",
                        "method_id": method,
                        "cell_id": [f"{role}_{index}" for index in range(size)],
                        "donor_id": [f"{role}_donor_{index:02d}" for index in donor],
                        "role": role,
                        "confidence": np.round(1.0 / (1.0 + np.exp(-logit)), 6),
                        "correctness": (rng.random(size) < probability).astype(int),
                        "predicted_class": predicted,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


EXAMPLE_README = """# Minimal EmbeddingBench audit

This synthetic example has three methods in one deployment. Their target-domain
behavior differs by construction:

- `GlobalDrift` is overconfident for every predicted type;
- `TypeDrift` is underconfident for one predicted type and overconfident for the
  other, so the two errors partly cancel in the pooled mapping;
- `Stable` keeps the source relation between confidence and correctness.

```bash
embedding-bench audit run --predictions predictions.csv --protocol protocol.yaml --out results
```
"""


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
    readme.write_text(EXAMPLE_README, encoding="utf-8")
    return {"predictions": predictions, "protocol": protocol, "readme": readme}
