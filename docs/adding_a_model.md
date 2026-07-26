# Adding a new scFM

Adding a model requires one prediction table and one registry command.

## 1. Export predictions

For every deployment scenario, export the roles:

- `source_mapping`
- `target_development`
- `target_evaluation`

The table must include:

```text
scenario_id
cell_id
donor_id
role
confidence
```

Provide either `correctness`, or both `true_label` and `predicted_class`.
`method_id` is optional in a per-method file. If present, it must exactly match
the registered identifier.

The embedding dimension, checkpoint framework and model architecture do not
enter the statistical API. Store those details under the manifest `metadata`
field or in the producer repository.

## 2. Register the model

```bash
embedding-bench study add-method path/to/study \
  --method-id MyModel \
  --display-name "My model" \
  --kind scfm \
  --predictions path/to/my_model_predictions.parquet
```

## 3. Validate matrix coverage

```bash
embedding-bench study validate path/to/study
```

By default, every active method must cover every observed scenario. This
prevents silent changes in comparison denominators. For an explicitly
exploratory incomplete matrix, set:

```yaml
analysis:
  require_complete_method_scenario_matrix: false
```

## 4. Run

```bash
embedding-bench study run path/to/study
```

All tables, panel dimensions, positive-pair denominators and figure source
data are regenerated from the active registry. No method name or method count
is hard-coded.
