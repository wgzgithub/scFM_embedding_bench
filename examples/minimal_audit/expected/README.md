# Expected scientific behavior

The synthetic input contains two method–scenario pairs:

- `MappingDriftModel` must be `MATERIAL_HEADROOM_POSITIVE`;
- `StableModel` must be `NO_MATERIAL_GAP_TO_RECOVER`.

Both frozen recovery estimators should complete for the positive pair. Exact
floating-point values are checked by the package test suite rather than frozen
as hand-maintained text.
