# Prediction-table schema

EmbeddingBench accepts CSV or Parquet. Each row is one cell for one method in
one deployment scenario.

When registering a file for a single method with `study add-method`, you can omit
`method_id`. The study registry supplies it.

Required columns:

| Column | Meaning |
|---|---|
| `scenario_id` | Deployment scenario identifier |
| `method_id` | Model, representation or baseline identifier |
| `cell_id` | Cell identifier, unique within scenario and method |
| `donor_id` | Independent biological donor |
| `role` | One of the four roles below |
| `confidence` | Raw confidence in `[0, 1]`, usually the maximum softmax probability (MSP) |

Supply correctness as a binary `correctness` column, or as both `true_label` and
`predicted_class`. If all are present they must agree exactly.

Optional columns:

| Column | Meaning |
|---|---|
| `predicted_class` | Predicted cell type. Required for type-specific recalibration. Without it the audit runs with the global mapping only and records `NOT_RUN_NO_PREDICTED_CLASS`. |
| `analysis_weight` | Strictly positive cell weight, for example the inverse inclusion probability divided by the donor's total. Normalized to sum to one within each role. |

When `predicted_class` is present, every row needs a value.

## Roles

| `role` | Use | Term in the manuscript |
|---|---|---|
| `source_mapping` | Fits the source mapping | source-recalibration donors |
| `source_evaluation` | Optional. Source AUROC and rank gap only | source-evaluation donors |
| `target_development` | Fits every target mapping | target-recalibration donors |
| `target_evaluation` | Evaluates every loss and error rate; never used to fit | target-evaluation donors |

Target-development and target-evaluation donors must be disjoint. Donors used to
train the classifier should not appear in the table.

## Weights

`input.weighting` in the protocol selects the weights:

- `auto` (default) uses `analysis_weight` when the column is present and
  otherwise weights donors equally;
- `donor_equal` ignores `analysis_weight`;
- `provided` stops if `analysis_weight` is missing.

Donor-equal weights give each donor the same total within a role and each cell
the same weight within its donor. Provided weights are used as given: the package
does not check that they give donors equal totals. `input_validation.json`
records which weights were used.

For capped or stratified samples, supply the sampling weights explicitly.
For the manuscript's donor-equal analysis, let each sampled cell contribute
the inverse of its inclusion probability. Divide by the sum of these values
within its donor, then by the number of donors in the role. Do this separately
for each method, deployment and role. The package cannot infer inclusion
probabilities from sampled cells alone.

Study files must agree on their registered method and, by default, cover
the same set of scenarios.
