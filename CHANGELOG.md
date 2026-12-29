# Changelog

## 0.2.0 — unreleased

Protocol 2.0.0, dated 2026-12-23.

- Integrated the new protocol into the reusable study workflow, including
  matched acceptance and recovery by mapping.

- Added protocol 2.0.0 (`audit/protocols/default_v2.yaml`) and made it the default.
  Platt scaling with a positive slope replaces the natural cubic spline as the
  source and target mapping.
- Reason: the accompanying manuscript reports Platt scaling for its main results. A
  positive slope cannot reverse the order of raw MSP, and the global and
  type-specific mappings share one functional form.
- **Platt scaling was chosen after reviewing results.** Analyses of the data that
  motivated the choice are exploratory under this protocol.
- Protocol 1.0.0 (`default_v1.yaml`) is unchanged and still runs with its original
  estimators, gate and recovery rule. The spline is also selectable as
  `natural_cubic_spline` in protocol 2.0.0.
- Added type-specific recalibration by predicted cell type, using the optional
  `predicted_class` column. Types with fewer than 20 labeled cells or one outcome
  use the global mapping.
- Added `L_raw`, `Q_CC`, the global, type-specific and extra gains, and the AUROC
  rank gap of raw MSP.
- Added error rates among accepted predictions at 50, 60, 70, 80 and 90%
  acceptance, with fractional acceptance of ties and paired donor-bootstrap
  intervals.
- Added recovery relative to raw MSP. Each mapping is measured against its own full
  gain with a strict criterion: 2.5th percentile of the gain above zero, 20th
  percentile of the recovered fraction at or above the target, and both sustained
  at all larger tested counts.

Changes in behavior:

- A protocol without `protocol_version` now resolves to 2.0.0 instead of 1.0.0.
  Files written for 1.0.0 must state their version.
- `predicted_class` may be supplied without `true_label` when `correctness` is
  present, and may not contain missing values.
- The CLI commands accept a missing `--protocol` and then use the default. `run` and
  `example` print `combinations` instead of `pairs` and `positive_pairs`.
- The packaged example has three methods and uses protocol 2.0.0.
- Removed `audit compatibility-check`, which compared results with files outside this
  repository.

## 0.1.1 — 2026-07-26

- Added the reusable `embedding-bench study` workflow.
- Added explicit method manifests and add/remove/list commands.
- Added dynamic method–scenario assembly and complete-matrix validation.
- Added immutable study runs with stable tables, source data and checksums.
- Added method-count-agnostic academic figures with standalone panel exports.
- Added guides for study execution, model addition and output organization.

## 0.1.0

- Added a stable prediction-table API for donor-aware reliability audits.
- Added Q/M decomposition with an explicit finite-sample residual.
- Added the strict material-gap gate and finite-target-donor recovery.
- Added a versioned protocol, deterministic donor permutations and fit-failure
  retention.
- Added public CLI commands, a synthetic example, package tests and release
  metadata.

This release does not include foundation-model inference or project data.
