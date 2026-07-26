# Output layout

Every run is immutable and self-describing.

```text
results/runs/<run_id>/
├── README.md
├── run_manifest.json
├── inputs/
│   └── combined_predictions.parquet
├── protocol/
│   ├── resolved_protocol.yaml
│   ├── protocol_sha256.txt
│   └── protocol_freeze_receipt.json
├── audit/
│   ├── decomposition.csv
│   ├── material_gap_gate.csv
│   ├── finite_donor_recovery.parquet
│   ├── recovery_summary.csv
│   ├── bootstrap_summary.csv
│   ├── fit_failure_registry.csv
│   └── ...
├── tables/
│   ├── pair_summary.csv
│   ├── method_summary.csv
│   ├── scenario_summary.csv
│   ├── recovery_summary.csv
│   ├── bootstrap_summary.csv
│   └── fit_failure_registry.csv
├── figures/overview/
│   ├── main.pdf
│   ├── main.png
│   ├── panel_A.pdf
│   ├── panel_A.png
│   ├── panel_B.pdf
│   ├── panel_B.png
│   ├── panel_C.pdf
│   ├── panel_C.png
│   ├── figure_manifest.json
│   └── source_data/
└── manifests/
    ├── resolved_study.yaml
    ├── method_<id>.yaml
    ├── input_manifest.json
    └── validation.json
```

`pair_summary.csv` is the main scientific table. It joins descriptive target
metrics, \(L_0\), \(L^*\), \(Q\), \(M\), residual, material gap and gate status
using one row per method–scenario pair.

Large replicate-level recovery output remains Parquet under `audit/`. Compact
publication-facing summaries are copied into `tables/`.

`run_manifest.json` records SHA256 for every generated file. The active pointer
contains only the selected run ID and manifest hash; it is not a second source
of scientific truth.
