# Contributing

EmbeddingBench separates public statistical logic from project-specific model
and data workflows. Contributions to the public audit layer should:

1. preserve donor as the independent unit;
2. keep target-evaluation donors out of every fitted object;
3. add synthetic tests for any changed scientific definition;
4. version changes to protocol defaults;
5. retain fit failures and finite-sample decomposition residuals;
6. avoid dependencies on model checkpoints or local canonical registries.

Run the public checks before submitting changes:

```bash
python -m compileall src
pytest -q tests/audit tests/test_phase4_synthetic_core.py
python -m build
```

The copyright holder in `LICENSE` must be confirmed by the authors before the
first public release.
