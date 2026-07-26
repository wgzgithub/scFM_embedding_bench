# Reusable study workflow

The public workflow separates model production from statistical analysis.

```text
scFM or baseline
    ↓ saved cell-level predictions
method manifest
    ↓ explicit ordered registry
joint donor-aware validation
    ↓
frozen audit protocol
    ↓
pair endpoints → gate → finite-donor recovery
    ↓
dynamic tables + dynamic academic figures
```

## Step 1 — Initialize

`embedding-bench study init` creates:

```text
study.yaml
protocol.yaml
methods/
data/predictions/
results/runs/
```

`study.yaml` is the sole project entrypoint. It records the ordered method
manifests, protocol path, results directory, matrix rule and figure contract.
It does not search for files by `glob`, modification time or `latest`.

## Step 2 — Register methods

Each YAML manifest records:

```yaml
schema_version: "1.0"
method_id: scGPT
display_name: scGPT
kind: scfm
predictions: /absolute/or/relative/path/to/predictions.parquet
metadata:
  software_version: optional
  citation: optional
```

The active method order is the order of manifest paths in `study.yaml`.
Removing a method only removes it from this list. Its manifest and data remain
available for audit history.

## Step 3 — Validate and run

`study validate` checks:

- manifest schemas and unique method identifiers;
- one finite confidence per cell;
- correctness or label consistency;
- target-development/evaluation donor separation;
- donor-equal or supplied weights;
- expected method–scenario matrix completeness.

`study run` then creates a unique immutable run. It freezes and hashes the
protocol before scientific computation. The same combined prediction table
feeds decomposition, gating, uncertainty and recovery.

## Step 4 — Report and reuse

The reporting layer reads only saved run tables. Method and scenario orders
come from the run manifest. Adding or removing methods therefore changes rows,
dimensions and denominators without changing plotting code.

`study render` can create another figure directory from a completed run. It
does not rerun statistics.

## Boundary of responsibility

EmbeddingBench does not define how a foundation model creates embeddings or
how a source-trained probe creates predictions. Producers remain responsible
for freezing those assets and exporting the standard prediction table.
EmbeddingBench begins at that stable interface.
