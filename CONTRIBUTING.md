# Contributing

EmbeddingBench separates public statistical logic from project-specific model
and data workflows. Contributions to the public audit layer should:

1. preserve donor as the independent unit;
2. keep target-evaluation donors out of every fitted object;
3. add synthetic tests for any changed scientific definition;
4. version changes to protocol defaults;
5. retain fit failures and finite-sample decomposition residuals;
6. avoid dependencies on model checkpoints or local canonical registries.
7. derive method and scenario counts from manifests and input tables;
8. keep figure source data beside every rendered academic figure.

Run the public checks before submitting changes:

```bash
python -m compileall src
pytest -q
python -m build
```

Changes to the study layer must test at least two different active method
counts. New plotting code must export PDF and RGB 600-dpi PNG, must not export
SVG, and must not encode model names or a fixed method count.

Project-specific historical implementations are retained under `archive/` and
must not be imported or included in release distributions.
