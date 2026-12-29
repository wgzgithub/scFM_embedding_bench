# Versioned audit protocol

A protocol fixes the mappings, thresholds, acceptance fractions, donor counts,
random orderings and bootstrap settings of an audit. Two versions are supported.

| `protocol_version` | Packaged file | Mappings | Recovery measured against |
|---|---|---|---|
| `2.0.0` (default) | `default_v2.yaml` | Platt scaling with a positive slope, global and by predicted type | raw MSP |
| `1.0.0` | `default_v1.yaml` | natural cubic spline, global | source mapping |

Version 2.0.0 is dated 2026-12-23. Platt scaling was chosen after the results of
the spline analysis had been reviewed, because a positive slope rules out reversals
of the MSP order and gives the global and type-specific mappings the same form.
Results that motivated the change are therefore exploratory under 2.0.0.
Version 1.0.0 was not edited, and its results are unchanged.

A protocol file may list only the fields it changes; the rest come from the default
of its version. A file without `protocol_version` is read as 2.0.0. Protocol 2.0.0
rejects unknown fields, so a file written for 1.0.0 must state its version.

## Fields of protocol 2.0.0

| Field | Default | Notes |
|---|---|---|
| `input.weighting` | `auto` | `auto`, `donor_equal` or `provided` |
| `input.minimum_target_evaluation_donors` | 2 | |
| `mappings.source_estimator` | `global_platt` | or `natural_cubic_spline` |
| `mappings.target_estimator` | `global_platt` | or `natural_cubic_spline` |
| `mappings.type_specific_estimator` | `type_specific_platt` | or `none` |
| `mappings.type_specific_minimum_cells` | 20 | both outcomes are also required |
| `gain_threshold.delta` | 0.005 | strict inequality |
| `matched_acceptance.fractions` | 0.5, 0.6, 0.7, 0.8, 0.9 | |
| `recovery.comparator` | `raw_msp` | fixed |
| `recovery.mappings` | `global`, `type_specific` | |
| `recovery.donor_counts` | 1, 2, 3, 4, 5, 10, 15, 20, 30 | counts not below the available donors are skipped |
| `recovery.orderings` | 1000 | |
| `recovery.target_fractions` | 0.25, 0.5, 0.75, 0.9 | |
| `recovery.criterion` | `strict_sustained_v1` | fixed; see the scientific definitions |
| `uncertainty.unit` | `donor` | fixed; a cell bootstrap is rejected |
| `uncertainty.bootstrap_replicates` | 2000 | |

`recovery.seed` and `uncertainty.seed` are both 20260714 by default.

## Freezing

Freeze a protocol before analysis:

```bash
embedding-bench audit freeze-protocol --protocol protocol.yaml --out frozen
```

The command writes the resolved YAML, its SHA256 and a receipt. Without
`--protocol` it freezes the packaged default. `audit run` accepts the expected
SHA256 and stops if the protocol differs.
