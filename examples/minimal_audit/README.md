# Minimal EmbeddingBench audit

This synthetic example has three methods in one deployment. Their target-domain
behavior differs by construction:

- `GlobalDrift` is overconfident for every predicted type;
- `TypeDrift` is underconfident for one predicted type and overconfident for the
  other, so the two errors partly cancel in the pooled mapping;
- `Stable` keeps the source relation between confidence and correctness.

```bash
embedding-bench audit run --predictions predictions.csv --protocol protocol.yaml --out results
```
