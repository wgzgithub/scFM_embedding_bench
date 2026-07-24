# Versioned audit protocol

The v0.1.0 protocol has one schema version, `1.0.0`. It fixes input columns,
mapping estimators, the material-gap threshold, finite-donor budgets,
permutation counts and donor-bootstrap settings.

Freeze a protocol before analysis:

```bash
embedding-bench audit freeze-protocol --protocol protocol.yaml --out frozen
```

The command writes the resolved YAML, SHA256 and a receipt. `audit run` accepts
the expected SHA256 and fails if the protocol differs.

The default stable-recovery boundary is the first budget from which all tested
higher budgets satisfy:

- 2.5th percentile absolute Brier improvement greater than zero;
- median recovery fraction at least 0.25;
- probability of improvement over `L0` at least 0.80.

This rule is inherited from the frozen project analysis and is not selected
from a new dataset.
