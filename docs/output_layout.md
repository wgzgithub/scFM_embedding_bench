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
│   ├── gain_thresholds.csv
│   ├── matched_acceptance.csv
│   ├── recovery_boundaries.csv
│   ├── finite_donor_recovery.parquet
│   ├── recovery_summary.csv
│   ├── bootstrap_summary.csv
│   ├── fit_failure_registry.csv
│   └── ...
├── tables/
│   ├── pair_summary.csv
│   ├── method_summary.csv
│   ├── scenario_summary.csv
│   ├── matched_acceptance.csv
│   ├── donor_counts.csv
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
metrics, `L_raw`, `L0`, `Q`, `Q_CC`, `M`, residual, gains and threshold flags
using one row per method–scenario pair.

Under protocol 2.0.0, panel A shows the source-to-target material gap.
Recovery in panel C uses each mapping's own gain over raw confidence.
The panel shows the configured target closest to 50%. The study table
`tables/recovery_summary.csv` reports boundaries for all configured targets.
`tables/donor_counts.csv` contains the per-count summary from the audit.
The legacy 1.0.0 protocol retains its original gate and output layout.

Large replicate-level recovery output remains Parquet under `audit/`. Compact
publication-facing summaries are copied into `tables/`.

`run_manifest.json` records SHA256 for every generated file. The active pointer
contains only the selected run ID and manifest hash; it is not a second source
of scientific truth.
