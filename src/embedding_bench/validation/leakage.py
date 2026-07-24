"""Machine-readable lineage validation for learned objects."""

from __future__ import annotations

import pandas as pd


class LeakageError(ValueError):
    """Raised for any outer/inner/target-label lineage violation."""


def audit_learned_objects(manifest: pd.DataFrame, outer_manifest: pd.DataFrame) -> dict[str, object]:
    required = {"object_kind", "outer_fold", "training_donors", "training_tissues", "target_labels_used"}
    missing = required - set(manifest.columns)
    if missing:
        raise LeakageError(f"learned object manifest lacks {sorted(missing)}")
    failures: list[dict[str, object]] = []
    for index, row in manifest.iterrows():
        heldout = set(outer_manifest.loc[outer_manifest.outer_fold.eq(int(row.outer_fold)), "donor"])
        trained = {value for value in str(row.training_donors).split(";") if value}
        if heldout & trained:
            failures.append({"row": int(index), "kind": "outer_donor", "donors": sorted(heldout & trained)})
        if row.object_kind in {"probe_tuning", "probe_refit", "source_calibrator", "margin_standardization", "selective_threshold"}:
            if str(row.training_tissues) != "source":
                failures.append({"row": int(index), "kind": "target_tissue_in_source_object"})
            if bool(row.target_labels_used):
                failures.append({"row": int(index), "kind": "target_labels_in_source_object"})
        if "inner_training_donors" in manifest.columns and "inner_evaluation_donors" in manifest.columns:
            inner_train = {value for value in str(row.inner_training_donors).split(";") if value}
            inner_eval = {value for value in str(row.inner_evaluation_donors).split(";") if value}
            if inner_train & inner_eval:
                failures.append({"row": int(index), "kind": "inner_donor", "donors": sorted(inner_train & inner_eval)})
    return {"status": "PASS" if not failures else "FAIL", "failure_count": len(failures), "failures": failures, "objects_checked": int(len(manifest))}


def require_no_leakage(manifest: pd.DataFrame, outer_manifest: pd.DataFrame) -> dict[str, object]:
    audit = audit_learned_objects(manifest, outer_manifest)
    if audit["status"] != "PASS":
        raise LeakageError(f"NO_GO_PIPELINE: {audit['failures']}")
    return audit
