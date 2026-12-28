"""Evaluation operations: grouped CV with a leakage audit, calibration, domain.

Each function wraps one Phase 3 primitive and turns its report into an operation
outcome with an explicit verdict, the numbers behind it, and the limitations a
reader needs. A detected leak is a *result*, not an exception: the outcome carries
the findings and marks the design as unusable for selection so a caller cannot
mistake it for a clean run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.ml_operations.datasets import SPLIT_STRATEGIES, load_frame
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.semantics import (
    DataProvenance,
    data_provenance,
    provenance_note,
    summarise_folds,
)
from enzyme_x.prediction.domain.applicability import assess_domain, build_domain_reference
from enzyme_x.prediction.evaluation.leakage import audit_leakage
from enzyme_x.prediction.splits.strategies import make_cv_splits, row_groups


def grouped_cv_leakage_audit(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    strategy: str = "sequence_cluster",
    n_splits: int = 5,
    seed: int | None = None,
) -> OperationOutcome:
    """Split the dataset under a grouped strategy and audit it for leakage.

    The audit runs on the exact groups a run would use, so a `leakage_detected`
    verdict here is the same one a training run would face.
    """
    if strategy not in SPLIT_STRATEGIES:
        return unavailable(
            "cv.leakage_audit",
            f"unknown split strategy {strategy!r}",
            hints=[f"choose one of {list(SPLIT_STRATEGIES)}"],
            parameters={"target_key": target_key, "strategy": strategy},
        )
    try:
        frame = load_frame(service, target_key, dataset_id=dataset_id)
    except EnzymeXError as exc:
        return unavailable(
            "cv.leakage_audit",
            str(exc),
            hints=["build or inspect a dataset version first"],
            parameters={"target_key": target_key, "dataset_id": dataset_id},
        )
    groups = row_groups(
        frame.rows, strategy=strategy, cluster_assignments=frame.cluster_assignments
    )
    resolved_seed = int(
        seed if seed is not None else getattr(service.settings, "prediction_random_seed", 42)
    )
    splits, split_meta = make_cv_splits(
        frame.n_rows, groups, strategy=strategy, n_splits=n_splits, seed=resolved_seed
    )
    report = audit_leakage(
        frame.rows,
        splits if splits else None,
        strategy=strategy,
        feature_columns=list(frame.X.columns),
    )
    verdict = str(report.get("verdict") or "unknown")
    findings = list(report.get("findings") or [])
    critical = int(report.get("n_critical") or 0)
    high = int(report.get("n_high") or 0)
    provenance = data_provenance(is_synthetic=frame.is_synthetic)
    warnings: list[str] = []
    if verdict == "leakage_detected":
        warnings.append(
            f"{critical} critical and {high} high-severity leakage finding(s); metrics from "
            "this design must not be used for selection"
        )
    if not split_meta.get("estimable"):
        warnings.append(f"CV is not estimable under {strategy}: {split_meta.get('reason')}")
    if strategy == "random":
        warnings.append("random split: diagnostic only, never generalization evidence")
    if provenance is DataProvenance.SYNTHETIC_FIXTURE:
        warnings.append(provenance_note(provenance))
    usable = bool(split_meta.get("estimable")) and critical == 0 and verdict != "leakage_detected"
    return outcome(
        "cv.leakage_audit",
        result={
            "target_key": target_key,
            "dataset": frame.describe(),
            "strategy": strategy,
            "seed": resolved_seed,
            "n_splits_requested": int(n_splits),
            "split_metadata": split_meta,
            "verdict": verdict,
            "n_critical": critical,
            "n_high": high,
            "findings": findings,
            "row_audit": report.get("row_audit"),
            "split_audit": report.get("split_audit"),
            "note": report.get("note"),
            "usable_for_selection": usable,
            "group_counts": _group_counts(frame.rows, strategy),
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=(
            OperationStatus.OK
            if usable
            else (
                OperationStatus.PARTIAL if split_meta.get("estimable") else OperationStatus.FAILED
            )
        ),
        warnings=warnings,
        parameters={
            "target_key": target_key,
            "dataset_id": frame.dataset.id,
            "strategy": strategy,
            "n_splits": int(n_splits),
            "seed": resolved_seed,
        },
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[frame.dataset.id],
        checksums={"dataset_checksum": str(frame.dataset_checksum or "")},
        limitations=[
            "the audit checks what it can see in this dataset; identical proteins hidden "
            "behind different accessions are not detectable",
            "a clean verdict is not proof of generalization, only the absence of the specific "
            "leaks the audit tests",
            "splits are proposed, not executed; training applies the same groups and records them",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": frame.dataset_checksum,
        },
    )


def _group_counts(rows: Sequence[Mapping[str, Any]], strategy: str) -> dict[str, int]:
    if strategy in {"sequence_cluster", "protein"}:
        keys = {str(row.get("cluster_key") or row.get("protein_id")) for row in rows}
    elif strategy == "publication":
        keys = {str(row.get("publication_id") or "unknown_publication") for row in rows}
    else:
        keys = {str(row.get("protein_id")) for row in rows}
    return {"n_rows": len(rows), "n_groups": len(keys)}


def uncertainty_calibration(service: Any, run_id: str) -> OperationOutcome:
    """Calibration and conformal coverage read from a run's stored OOF predictions."""
    try:
        audit = service.uncertainty_audit(run_id)
    except EnzymeXError as exc:
        return unavailable(
            "uncertainty.audit",
            str(exc),
            hints=["inspect the run first; the audit needs a completed run with OOF output"],
            parameters={"run_id": run_id},
        )
    if audit.get("status") != "ready":
        return unavailable(
            "uncertainty.audit",
            str(audit.get("reason") or "no calibration evidence is stored for this run"),
            hints=["re-train the run so its out-of-fold predictions are written"],
            parameters={"run_id": run_id},
        )
    coverage = audit.get("coverage_report") or {}
    empirical = coverage.get("empirical_coverage")
    width = coverage.get("mean_interval_width")
    warnings: list[str] = []
    if empirical is not None and coverage.get("n"):
        nominal = 1.0 - float(audit.get("alpha", 0.1) or 0.1)
        if empirical < nominal - 0.1:
            warnings.append(
                f"empirical coverage {empirical:.2f} is well below the nominal {nominal:.2f}: "
                "intervals are too narrow for this data"
            )
    if audit.get("stored_conformal") is None:
        warnings.append("no stored conformal interval: only the descriptive coverage is reported")
    return outcome(
        "uncertainty.audit",
        result={
            "run_id": run_id,
            "model_key": audit.get("model_key"),
            "coverage_report": coverage,
            "empirical_coverage": empirical,
            "mean_interval_width": width,
            "stored_conformal": audit.get("stored_conformal"),
            "cross_conformal": audit.get("cross_conformal"),
            "method_audit": audit.get("method_audit"),
        },
        status=OperationStatus.OK,
        warnings=warnings,
        parameters={"run_id": run_id},
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[run_id],
        limitations=[
            "coverage measured on the same out-of-fold residuals used for calibration is "
            "descriptive, not an independent finite-sample guarantee",
            "a narrow interval on synthetic data says nothing about real measurement error",
        ],
        provenance={"data_provenance": DataProvenance.UNKNOWN.value, "run_id": run_id},
    )


def applicability_domain(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    candidates: Sequence[Mapping[str, Any]] | None = None,
) -> OperationOutcome:
    """Build the training-domain reference and assess candidate feature dicts.

    Candidates must use the assembled column names (`cond_*`, `desc_*`,
    `struct_*`); an embedding vector is passed under ``__embedding__``.
    """
    try:
        frame = load_frame(service, target_key, dataset_id=dataset_id)
    except EnzymeXError as exc:
        return unavailable(
            "domain.assess",
            str(exc),
            hints=["build or inspect a dataset version first"],
            parameters={"target_key": target_key, "dataset_id": dataset_id},
        )
    embedding_cols = frame.block_columns.get("embedding", [])
    reference = build_domain_reference(frame.X, embedding_cols=embedding_cols, y=frame.y)
    expected_numeric = [col for col in frame.columns["numeric"] if col not in embedding_cols]
    assessments: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates or []):
        payload = dict(candidate)
        assessment = assess_domain(payload, reference, expected_numeric=expected_numeric or None)
        assessments.append({"candidate_index": index, "assessment": assessment})
    provenance = data_provenance(is_synthetic=frame.is_synthetic)
    warnings: list[str] = []
    if not embedding_cols:
        warnings.append(
            "this dataset has no embedding block, so domain assessment is limited to tabular "
            "feature ranges"
        )
    if candidates and not expected_numeric:
        warnings.append("no numeric training columns were found to compare candidates against")
    counts = {"in_domain": 0, "borderline": 0, "out_of_domain": 0}
    for item in assessments:
        status = str(item["assessment"].get("status"))
        if status in counts:
            counts[status] += 1
    return outcome(
        "domain.assess",
        result={
            "target_key": target_key,
            "dataset": frame.describe(),
            "reference": reference,
            "n_feature_ranges": len(reference.get("feature_ranges") or {}),
            "embedding_cols": len(embedding_cols),
            "assessments": assessments,
            "status_counts": counts,
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=OperationStatus.OK,
        warnings=warnings,
        parameters={
            "target_key": target_key,
            "dataset_id": frame.dataset.id,
            "n_candidates": len(candidates or []),
        },
        claim_class=ClaimClass.MODEL_PREDICTION if candidates else ClaimClass.DATABASE_ANNOTATION,
        source_ids=[frame.dataset.id],
        checksums={"dataset_checksum": str(frame.dataset_checksum or "")},
        limitations=[
            "the domain is defined by the training rows of this version; a rebuilt dataset "
            "has a different domain",
            "being in-domain means feature values resemble training data, not that a "
            "prediction is correct",
            "candidates must carry the assembled column names; missing features reduce the "
            "assessed fraction",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": frame.dataset_checksum,
        },
    )


def fold_summary_for_run(service: Any, run_id: str) -> list[dict[str, Any]]:
    """Per-metric fold summaries for one run (shared with the report exporter)."""
    detail = service.get_run(run_id)
    folds = (detail.get("split_summary") or {}).get("fold_metrics") or []
    rows = [fold for fold in folds if isinstance(fold, dict)]
    if not rows:
        oof = detail.get("oof_metrics") or {}
        rows = [oof] if oof else []
    return [item.model_dump(mode="json") for item in summarise_folds(rows)]


def describe_array(values: np.ndarray) -> dict[str, Any]:
    """Small numeric description used in reports (never an array over the wire)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"n": 0}
    return {
        "n": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


__all__ = [
    "applicability_domain",
    "describe_array",
    "fold_summary_for_run",
    "grouped_cv_leakage_audit",
    "uncertainty_calibration",
]
