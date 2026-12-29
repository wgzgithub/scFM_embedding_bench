# Scientific definitions

These definitions describe protocol 2.0.0, the default. Protocol 1.0.0 is
summarized at the end.

Let `C` be prediction correctness (0 or 1), `s` the raw confidence (MSP) and `w`
the cell weight. Every quantity below is computed on target-evaluation donors,
which no fit uses.

## Mappings

| Symbol | Mapping | Fitted on |
|---|---|---|
| `g_s(s)` | global source mapping | source-mapping donors |
| `g_t(s)` | global target mapping | all target-development donors |
| `g_cc(s, k)` | type-specific target mapping for predicted type `k` | all target-development donors |

**Global Platt scaling.** `g(s) = sigmoid(a * logit(s) + b)` with `a > 0`. The fit
minimizes the weighted negative log likelihood with a small ridge toward `a = 1`,
`b = 0`. Confidence and returned probabilities are clipped to `[1e-6, 1 - 1e-6]`.
The mapping cannot reverse the order of raw MSP. Clipping can turn extreme values
into ties.

**Type-specific Platt scaling.** The same model is fitted separately for each
predicted type that has at least 20 labeled cells and both correct and incorrect
predictions in the fitting data. Every other predicted type uses the global Platt
mapping. The true label only supplies correctness; it is not an input to the
score. Order is preserved within a type but can change between types.

**Natural cubic spline.** `natural_cubic_spline` can replace Platt scaling as the
global source mapping, the global target mapping or both. It is not constrained to
be increasing, so it can change the order of cells. The type-specific mapping and
its fallback remain Platt scaling.

## Losses and gains

```text
L_raw = E[(C - s)^2]               raw MSP
L0    = E[(C - g_s(s))^2]          source mapping
Q     = E[(C - g_t(s))^2]          global target mapping
Q_CC  = E[(C - g_cc(s, k))^2]      type-specific target mapping
M     = E[(g_t(s) - g_s(s))^2]     confidence-mapping drift
R     = L0 - Q - M                 residual

material_gap       = L0 - Q
global_gain        = L_raw - Q
extra_gain         = Q - Q_CC
type_specific_gain = L_raw - Q_CC
```

The residual is the cross-term `2 E[(g_t - C)(g_s - g_t)]`. It is computed from
that expression, and the audit fails if `L0 = Q + M + R` does not hold to 1e-12.
`M` measures how far the two mappings differ. It is not the gain from replacing
one with the other, which is the material gap. `Q` is an empirical loss, not a
theoretical lower bound.

Each gain is compared with `delta` (0.005 by default) separately, and only a
strictly larger value counts.

`target_AUROC`, `source_AUROC` and `rank_gap` (target minus source) describe how
well raw MSP separates correct from incorrect predictions.

## Error rate at matched acceptance

For each score (raw MSP, global mapping, type-specific mapping), predictions are
accepted from the highest score down until 50, 60, 70, 80 or 90% of the evaluation
weight is accepted. The error rate is the accepted weight of incorrect predictions
divided by the accepted weight.

If a group of tied scores crosses the boundary, the same fraction of every cell in
the group is accepted. This equals the expected value under random tie-breaking.

Global Platt scaling gives the same error rates as raw MSP, because it keeps the
order. The only exception would be new ties from clipping at the acceptance
boundary; `global_mapping_max_abs_error_rate_change` in `validation.json` reports
the largest observed difference.

## Uncertainty

Donors are resampled with replacement and carry all of their evaluation cells.
Methods in one scenario with the same evaluation donors share the same draws.
Intervals are the 2.5th and 97.5th percentiles. Differences are paired within each
draw. The mappings are held fixed, so the intervals do not include uncertainty from
refitting them. Cells are never resampled.

## Recovery with few labeled donors

Target-development donors are put in random order, and each target mapping is
refitted on the first `k` donors. All methods in a scenario with the same donors
share the same orderings.

```text
gain(k)               = L_raw - L_k
recovered_fraction(k) = gain(k) / (full gain of the same mapping)
```

The full gain is `L_raw - Q` for the global mapping and `L_raw - Q_CC` for the
type-specific mapping. A mapping is analyzed only if its own full gain exceeds
`delta`. Fractions below zero and above one are kept.

A donor count meets the strict criterion for a target fraction when, across
orderings,

- the 2.5th percentile of the gain is above zero, and
- the 20th percentile of the recovered fraction is at or above the target.

`minimum_donors` is the smallest tested count that meets the criterion and at
which every larger tested count also meets it. Only counts below the number of
available target-development donors are tested, because at the full number every
ordering gives the full mapping. The percentiles use successful fits; `n_valid`
reports how many there were.

The result depends on the tested counts and on the available donors. It is not a
universal donor requirement, and it does not include the cost of finding out which
mapping to use.

## Protocol 1.0.0

Protocol 1.0.0 uses natural cubic splines for both mappings and reports `L0`,
`L_star` (equal to `Q`), `Q`, `M`, `R` and the material gap. Recovery starts from
combinations with a material gap above `delta` and is measured against the source
mapping: `(L0 - L_b) / (L0 - L_star)`. A count passes when the 2.5th percentile of
the improvement is above zero, the median recovered fraction is at least 0.25 and
at least 80% of orderings improve on `L0`.
