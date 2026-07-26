# EmbeddingBench

EmbeddingBench is a donor-aware Python toolkit for auditing confidence
reliability when frozen single-cell representations are deployed in a new
domain.

The package starts from saved cell-level predictions. It does **not** run
foundation models or train probes. A new scFM enters the same analysis by
registering one prediction table; the statistical code and figures do not
change when methods are added or removed.

EmbeddingBench reports:

- target-evaluation accuracy and raw-confidence diagnostics;
- source-mapping loss \(L_0\) and target-reference loss \(L^*\);
- information floor \(Q\), mapping drift \(M\), and the empirical residual;
- material remapping headroom under a fixed \(\delta\) gate;
- donor-aware uncertainty and finite-donor recovery;
- dynamic academic tables and PDF/600-dpi PNG figures.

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

## Low-level audit API

For a single combined prediction table, the original low-level API remains
available:

```bash
embedding-bench audit validate-input \
  --predictions predictions.parquet \
  --protocol protocol.yaml

embedding-bench audit run \
  --predictions predictions.parquet \
  --protocol protocol.yaml \
  --out audit_results
```

```python
from embedding_bench.audit import run_audit

result = run_audit(
    predictions="predictions.parquet",
    protocol="protocol.yaml",
    output_dir="audit_results",
)
```

## Scientific safeguards

- The material-gap rule is strict: `material_gap > delta`.
- Finite-donor mappings use target-development donors only.
- Bootstrap resampling uses donors, never cells.
- Fit failures remain explicit and are never converted into successes.
- \(M\) and \(L_0-L^*\) remain separate finite-sample quantities.
- Protocols, estimators, budgets, thresholds and seeds are versioned.
- Run directories are immutable and checksum-validated.

## Reproducibility

The reference environment and dependency lock are provided in [`envs/`](envs/).
The `Dockerfile` installs the package without including biological data or
model assets. The synthetic examples run on CPU.

Figure rendering requires an installed Arial regular and bold font. If Arial
is unavailable, analysis tables can still be generated with
`embedding-bench study run --skip-figures`; rendering fails explicitly with
`ARIAL_FONT_UNAVAILABLE` rather than silently substituting another font.

## Citation and license

EmbeddingBench is distributed under the
[BSD 3-Clause License](LICENSE). Citation metadata are available in
[`CITATION.cff`](CITATION.cff).

Copyright © 2026 Guangzheng Weng.
