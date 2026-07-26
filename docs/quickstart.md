# EmbeddingBench quickstart

Install the package:

```bash
python -m pip install -e .
embedding-bench --version
```

Run the reusable synthetic study:

```bash
embedding-bench study validate examples/reusable_study
embedding-bench study run examples/reusable_study
```

The command prints the immutable run directory. Inspect:

```text
tables/pair_summary.csv
tables/method_summary.csv
tables/scenario_summary.csv
figures/overview/main.pdf
figures/overview/main.png
figures/overview/source_data/
run_manifest.json
```

Create a new project:

```bash
embedding-bench study init my_study --project-id my_study
embedding-bench study add-method my_study \
  --method-id MyModel \
  --predictions /path/to/my_model_predictions.parquet
embedding-bench study validate my_study
embedding-bench study run my_study
```

The low-level single-table audit remains available:

```bash
embedding-bench audit example --out example_results
embedding-bench audit validate-run example_results
```

Neither workflow runs an embedding model or trains a probe.
