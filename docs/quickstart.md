# EmbeddingBench quickstart

Install the package:

```bash
python -m pip install .
embedding-bench --version
```

Run the packaged CPU-only example:

```bash
embedding-bench audit example --out example_results
embedding-bench audit validate-run example_results
```

Start an audit from templates:

```bash
embedding-bench audit init my_audit
embedding-bench audit validate-input \
  --predictions my_audit/predictions.csv \
  --protocol my_audit/protocol.yaml
embedding-bench audit freeze-protocol \
  --protocol my_audit/protocol.yaml \
  --out my_audit/frozen_protocol
embedding-bench audit run \
  --predictions my_audit/predictions.csv \
  --protocol my_audit/frozen_protocol/resolved_protocol.yaml \
  --protocol-sha256 "$(tr -d '\n' < my_audit/frozen_protocol/protocol_sha256.txt)" \
  --out my_audit/results
```

The template protocol uses few donor counts, orderings and bootstrap replicates so
that it finishes in seconds. For a real analysis, omit `--protocol` to use the
packaged default. With 1,000 orderings, recovery of the type-specific mapping took
about one minute per combination on one CPU core for 36 to 83 development donors.

From Python:

```python
from embedding_bench.audit import run_audit

result = run_audit("predictions.parquet", None, "results")
result.decomposition        # L_raw, L0, Q, M, residual, Q_CC and gains
result.matched_acceptance   # error rates at 50-90% acceptance
result.recovery_boundaries  # minimum donors per mapping and target fraction
```

## Output files

| File | Content |
|---|---|
| `decomposition.csv` | One row per combination: accuracy, AUROC, losses, `Q`, `M`, residual, gains, Platt parameters |
| `gain_thresholds.csv` | Each gain compared with `delta` |
| `matched_acceptance.csv` | Error rate among accepted predictions per score and acceptance fraction, with the paired donor-bootstrap interval of the difference from raw MSP |
| `bootstrap_summary.csv` | Donor-bootstrap intervals of the losses and gains |
| `finite_donor_recovery.parquet` | One row per ordering, donor count and mapping |
| `recovery_summary.csv` | Percentiles and the criterion at each donor count |
| `recovery_boundaries.csv` | Minimum sustained donor count per target fraction |
| `fit_failure_registry.csv` | Failed finite-donor fits |
| `input_validation.json`, `validation.json` | Input and result checks |
| `resolved_protocol.yaml`, `protocol_freeze_receipt.json`, `resolved_input_manifest.json`, `run_manifest.json` | Protocol, input and output identity |
| `report.md` | Short summary |

The audit starts from saved predictions. It never runs an embedding model or trains
a classifier. See the [input schema](input_schema.md), the [scientific
definitions](scientific_definitions.md) and the [protocol](protocol.md).
