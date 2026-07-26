# Reusable two-method study

This example demonstrates the project-level workflow with two synthetic
methods and one deployment scenario.

```bash
embedding-bench study validate examples/reusable_study
embedding-bench study run examples/reusable_study
```

To test method-set flexibility, remove and reactivate the baseline:

```bash
embedding-bench study remove-method examples/reusable_study \
  --method-id StableModel

embedding-bench study add-method examples/reusable_study \
  --method-id StableModel \
  --display-name "Stable model" \
  --kind baseline \
  --predictions data/StableModel_predictions.csv
```

The example protocol uses small bootstrap and permutation counts so it runs
quickly. It is not a production protocol.
