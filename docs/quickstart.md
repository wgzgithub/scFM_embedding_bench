# EmbeddingBench quickstart

Install the package:

```bash
python -m pip install .
embedding-bench --version
```

Run the packaged CPU-only example:

```bash
embedding-bench audit example --out example_results
embedding-bench audit validate-run example_results
```

Start an audit from templates:

```bash
embedding-bench audit init my_audit
embedding-bench audit validate-input \
  --predictions my_audit/predictions.csv \
  --protocol my_audit/protocol.yaml
embedding-bench audit freeze-protocol \
  --protocol my_audit/protocol.yaml \
  --out my_audit/frozen_protocol
embedding-bench audit run \
  --predictions my_audit/predictions.csv \
  --protocol my_audit/frozen_protocol/resolved_protocol.yaml \
  --protocol-sha256 "$(tr -d '\n' < my_audit/frozen_protocol/protocol_sha256.txt)" \
  --out my_audit/results
```

The audit starts from saved predictions. It never runs an embedding model or
trains a classification probe.
