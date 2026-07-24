# Scientific definitions

Let `C` be prediction correctness, `s` raw confidence, `g_s(s)` the mapping
fitted from source-mapping donors and `g_t(s)` the full target-development
reference.

On untouched target-evaluation donors, EmbeddingBench reports:

```text
L0      = E[(C - g_s(s))²]
L_star  = E[(C - g_t(s))²]
Q       = E[(C - g_t(s))²]
M       = E[(g_t(s) - g_s(s))²]
R       = L0 - Q - M
gap     = L0 - L_star
```

The finite-sample residual `R` is retained. The package does not replace
material gap with `M`.

A pair enters recovery only when `material_gap > delta`. At donor budget `b`,
the mapped target loss is `L_b` and:

```text
absolute_improvement = L0 - L_b
recovery_fraction = (L0 - L_b) / (L0 - L_star)
```

Negative values and values above one are valid diagnostics and are not clipped.
