# EmbeddingBench

EmbeddingBench is a donor-aware Python toolkit for auditing whether confidence
scores remain reliable when a frozen prediction pipeline is deployed in a new
domain.

The toolkit starts from saved cell-level predictions. It does **not** run
foundation models, generate embeddings, train probes or download biological
data. Any model can enter the same analysis once it provides predicted classes,
confidence scores and donor-aware source/target roles.

EmbeddingBench reports:

- source-mapping loss \(L_0\) and target-reference loss \(L^*\);
- the information floor \(Q\), mapping drift \(M\), and finite-sample
  decomposition residual;
- material remapping headroom under a fixed \(\delta\) gate;
- finite-donor recovery for prespecified mapping estimators;
- donor-level bootstrap uncertainty, fit failures and stable recovery
  boundaries.

## Installation

EmbeddingBench requires Python 3.11 or newer.

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e ".[test]"
```

## Run the synthetic example

```bash
embedding-bench --version
embedding-bench audit example --out example_results
embedding-bench audit validate-run example_results
```

The packaged example is synthetic and runs on CPU. It contains one
mapping-drift pair with material headroom and one below-gate pair.

## Analyze a prediction table

Create templates:

```bash
embedding-bench audit init my_audit
```

Validate a CSV or Parquet input:

```bash
embedding-bench audit validate-input \
  --predictions my_audit/predictions_template.csv \
  --protocol my_audit/protocol.yaml
```

Freeze the analysis protocol:

```bash
embedding-bench audit freeze-protocol \
  --protocol my_audit/protocol.yaml \
  --out my_audit/frozen_protocol
```

Run the audit with the recorded protocol SHA256:

```bash
embedding-bench audit run \
  --predictions predictions.parquet \
  --protocol my_audit/frozen_protocol/resolved_protocol.yaml \
  --protocol-sha256 <SHA256> \
  --out audit_results
```

Run directories are immutable by default and include decomposition, gate,
finite-donor recovery, bootstrap, fit-failure, provenance and checksum files.

## Input contract

Each row represents one cell prediction for one method and scenario. Required
columns are:

```text
scenario_id
method_id
cell_id
donor_id
role
confidence
```

Provide either binary `correctness`, or both `true_label` and
`predicted_class`. When both representations are present they must agree.

Allowed roles are:

```text
source_mapping
source_evaluation
target_development
target_evaluation
```

Target-development and target-evaluation donors must be disjoint.
Target-evaluation labels never enter mapping fits. If `analysis_weight` is
absent, EmbeddingBench uses donor-equal weights within each analysis role.

See [input schema](docs/input_schema.md) and
[scientific definitions](docs/scientific_definitions.md).

## Python API

```python
from embedding_bench.audit import run_audit

result = run_audit(
    predictions="predictions.parquet",
    protocol="protocol.yaml",
    output_dir="audit_results",
)

print(result.status)
print(result.decomposition)
print(result.gate)
print(result.recovery_summary)
```

The public API also exposes `validate_predictions`, `freeze_protocol`,
`decompose_reliability`, `apply_material_gap_gate`, and
`run_finite_donor_recovery`.

## Scientific safeguards

- The material-gap rule is strict: `material_gap > delta`.
- Finite-donor mappings use target-development donors only.
- Bootstrap resampling uses donors, never cells.
- Recovery fractions are not clipped; negative recovery and overshoot remain
  visible.
- Fit failures remain explicit and are never converted into successful fits.
- \(M\) and \(L_0-L^*\) are reported separately and are not assumed to be
  numerically identical in finite samples.
- Estimators, donor budgets and thresholds are fixed by the versioned protocol.

## Reproducibility

The reference environment and exact dependency list are provided in
[`envs/`](envs/). GitHub Actions tests Python 3.11, 3.12 and 3.13. The
`Dockerfile` installs the locked dependency set and contains no data or model
assets.

## Citation and license

EmbeddingBench is distributed under the
[BSD 3-Clause License](LICENSE). Citation metadata are available in
[`CITATION.cff`](CITATION.cff).

Copyright © 2026 Guangzheng Weng.

