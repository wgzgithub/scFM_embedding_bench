# EmbeddingBench

EmbeddingBench is a donor-aware Python toolkit for auditing whether the confidence
of a frozen cell-type annotation pipeline remains reliable when the pipeline is
applied to a new cohort.

The toolkit starts from saved cell-level predictions and donor metadata. It does
**not** run foundation models, generate embeddings, train classifiers or download
biological data. Any model can enter the same analysis once it provides predicted
classes, confidence scores and donor-aware source and target roles.

By default an audit

- fits Platt scaling with a positive slope on source and target donors, globally
  and by predicted cell type;
- reports the Brier loss of raw confidence and of each mapping, the decomposition
  into \(Q\), \(M\) and a residual, and the gain from global and type-specific
  recalibration;
- compares error rates among accepted predictions at 50 to 90% acceptance;
- estimates how many labeled target donors each mapping needs to recover a given
  share of its full gain over raw confidence;
- reports donor-level bootstrap intervals and fit failures.

Versions 0.1.0 and 0.1.1 used natural cubic splines. That protocol (`1.0.0`) still runs, and
the spline remains selectable under the current protocol (`2.0.0`). See the
[changelog](CHANGELOG.md).

## Installation

EmbeddingBench requires Python 3.11 or newer.

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e ".[test]"
```

## Recommended workflow: four steps

### 1. Create a study

```bash
embedding-bench study init my_study \
  --project-id my_cross_domain_benchmark \
  --title "My cross-domain benchmark"
```

New studies default to global and type-specific Platt scaling. Include the
`predicted_class` column for type-specific results. Existing protocol 1.0.0
studies keep their spline settings.

This creates one readable configuration, one protocol, a method registry and
an immutable results directory.

### 2. Register each method

```bash
embedding-bench study add-method my_study \
  --method-id scGPT \
  --display-name scGPT \
  --kind scfm \
  --predictions /path/to/scgpt_predictions.parquet

embedding-bench study add-method my_study \
  --method-id PCA128 \
  --display-name "PCA-128" \
  --kind baseline \
  --predictions /path/to/pca_predictions.parquet
```

Each file may contain one or many deployment scenarios. It must follow the
documented donor-aware prediction contract. Per-method files may omit
`method_id`; the registered identifier is then inserted during assembly.

### 3. Validate, then run

```bash
embedding-bench study validate my_study
embedding-bench study run my_study
```

`study run` performs the complete workflow:

1. resolve and hash method manifests and prediction files;
2. validate roles, donors, weights and the method–scenario matrix;
3. freeze the protocol and run the scientific audit;
4. write tables, figures, source data, manifests and checksums.

No model-specific branch exists in the analysis or plotting layer.

### 4. Inspect the immutable run

```text
my_study/results/
├── active_run.json
└── runs/<run_id>/
    ├── inputs/
    ├── protocol/
    ├── audit/
    ├── tables/
    ├── figures/overview/
    ├── manifests/
    ├── README.md
    └── run_manifest.json
```

Important tables include `pair_summary.csv`, `method_summary.csv`,
`scenario_summary.csv`, `recovery_summary.csv`, `bootstrap_summary.csv` and
`fit_failure_registry.csv`. Figure source tables are stored beside the
rendered figure.

Validate every recorded checksum:

```bash
embedding-bench study validate-run my_study/results/runs/<run_id>
```

Render a new figure directory from frozen tables without rerunning analysis:

```bash
embedding-bench study render my_study/results/runs/<run_id> \
  --out my_study/results/renders/<render_id>
```

## Adding or removing an scFM

Adding a method only changes the ordered registry:

```bash
embedding-bench study add-method my_study \
  --method-id NewModel \
  --predictions /path/to/new_model_predictions.csv
```

Removing a method does not delete its manifest or prediction data:

```bash
embedding-bench study remove-method my_study --method-id NewModel
```

The next run derives method counts, scenario counts, heatmap dimensions,
summary denominators and recovery rows from the active registry and observed
tables. There are no fixed 9-, 10- or 11-method assumptions.

See:

- [Study workflow](docs/study_workflow.md)
- [Adding a model](docs/adding_a_model.md)
- [Output layout](docs/output_layout.md)
- [Implementation map](docs/implementation_map.md)
- [Input schema](docs/input_schema.md)
- [Scientific definitions](docs/scientific_definitions.md)

## Run the synthetic example

```bash
embedding-bench --version
embedding-bench audit example --out example_results
embedding-bench audit validate-run example_results
```

The packaged example is synthetic and runs on CPU. Its three methods differ by
construction: one is overconfident for every predicted type, one has opposite errors
in two predicted types, and one is stable.

## Analyze a prediction table

Create templates:

```bash
embedding-bench audit init my_audit
```

Validate a CSV or Parquet input:

```bash
embedding-bench audit validate-input \
  --predictions my_audit/predictions.csv \
  --protocol my_audit/protocol.yaml
```

Freeze the analysis protocol, then run the audit with its recorded SHA256:

```bash
embedding-bench audit freeze-protocol \
  --protocol my_audit/protocol.yaml \
  --out my_audit/frozen_protocol
embedding-bench audit run \
  --predictions my_audit/predictions.csv \
  --protocol my_audit/frozen_protocol/resolved_protocol.yaml \
  --protocol-sha256 "$(tr -d '\n' < my_audit/frozen_protocol/protocol_sha256.txt)" \
  --out my_audit/results
```

Run directories are immutable by default. The [quickstart](docs/quickstart.md) lists
the output files.

## Input contract

Each row is one cell for one method and scenario. Required columns are
`scenario_id`, `method_id`, `cell_id`, `donor_id`, `role` and `confidence`.

Provide either binary `correctness`, or both `true_label` and `predicted_class`. When
both are present they must agree. Type-specific recalibration needs
`predicted_class`. Without it the audit runs with the global mapping only.

Roles are `source_mapping`, `source_evaluation`, `target_development` and
`target_evaluation`. Target-development and target-evaluation donors must be
disjoint, and target-evaluation labels never enter a fit. If `analysis_weight` is
absent, donors are weighted equally within each role.

See the [input schema](docs/input_schema.md), the [scientific
definitions](docs/scientific_definitions.md) and the [protocol](docs/protocol.md).

## Python API

```python
from embedding_bench.audit import run_audit

result = run_audit(
    predictions="predictions.parquet",
    protocol="protocol.yaml",
    output_dir="audit_results",
)

result.decomposition        # losses, Q, M, residual and gains
result.matched_acceptance   # error rates at 50-90% acceptance
result.recovery_boundaries  # minimum donors per mapping and target fraction
```

## Scientific safeguards

- Global Platt scaling keeps the order of raw confidence. Type-specific scaling can
  change the order between predicted types, but not within one.
- Every threshold on a gain is strict: only values above `delta` count.
- Mappings are fitted on source-mapping or target-development donors only.
- Bootstrap resampling uses donors, never cells.
- Recovered fractions are not clipped, so negative recovery and overshoot remain
  visible.
- Fit failures remain explicit and are never converted into successful fits.
- \(M\) and \(L_0-Q\) are reported separately. They are not the same quantity.
- Mappings, donor counts and thresholds are fixed by the versioned protocol.

Platt scaling was chosen as the default after results of the spline analysis had been
reviewed. Analyses of the data that motivated the choice are exploratory.

## Relation to the manuscript

This repository contains the package. The analysis scripts and frozen outputs of the
accompanying manuscript are not part of this version. Alternative classifiers,
repeated donor splits, leave-one-type-out experiments and fixed-cutoff audits are
separate analyses that the package does not run.

## Reproducibility

The reference environment and exact dependency list are provided in
[`envs/`](envs/). GitHub Actions tests Python 3.11, 3.12 and 3.13. The
`Dockerfile` installs the locked dependency set and contains no data or model
assets.

The study renderer requires Arial regular and bold. Use `--skip-figures`
for a tables-only study on systems without these fonts.

## Citation and license

EmbeddingBench is distributed under the [BSD 3-Clause License](LICENSE). Citation
metadata are available in [`CITATION.cff`](CITATION.cff).

Copyright © 2026 Guangzheng Weng.
