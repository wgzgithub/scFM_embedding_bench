# Expected behavior

The synthetic input contains three methods in one deployment. With the protocol in
this directory (`delta = 0.005`):

| Method | Global gain (`L_raw - Q`) | Extra gain by type (`Q - Q_CC`) |
|---|---|---|
| `GlobalDrift` | above `delta` | not above `delta` |
| `TypeDrift` | above `delta` | above `delta`, and much larger than the global gain |
| `Stable` | not above `delta` | not above `delta` |

- The global mapping has the same error rates as raw MSP at every acceptance
  fraction.
- For `TypeDrift`, the type-specific mapping has a lower error rate than raw MSP
  at 80% acceptance.
- Both mappings of `Stable` are reported as `NO_GAIN_ABOVE_THRESHOLD`; the other
  two methods enter recovery without failed fits.

The package test suite checks these statements.
