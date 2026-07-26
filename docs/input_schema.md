# Public prediction-table schema

EmbeddingBench accepts CSV or Parquet. Each row represents one cell for one
method in one deployment scenario.

Required columns:

| Column | Meaning |
|---|---|
| `scenario_id` | Deployment scenario identifier |
| `method_id` | Model, representation or baseline identifier |
| `cell_id` | Cell identifier, unique within scenario and method |
| `donor_id` | Independent biological donor |
| `role` | `source_mapping`, `source_evaluation`, `target_development` or `target_evaluation` |
| `confidence` | Raw scalar confidence in `[0, 1]` |

Supply either `correctness` as a binary column, or both `true_label` and
`predicted_class`. If both forms are present they must agree exactly.

`analysis_weight` is optional. Without it, the package gives each donor equal
total weight within each role and gives cells equal weight within donor.

Target-development and target-evaluation donors must be disjoint. Cell
bootstrap is not supported.

For the low-level `audit` interface, every listed column is required. For the
recommended `study` interface, each registered file represents exactly one
method, so `method_id` may be omitted. EmbeddingBench inserts the identifier
from the method manifest before joint validation. If `method_id` is present,
every value must match the manifest exactly.

By default, the study layer requires every active method to cover every
observed scenario. This protects summary denominators when methods are added
or removed.
