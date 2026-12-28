"""Comparison, replay and export.

A comparison here is allowed to say "these runs are comparable" and to show the
numbers; it is *not* allowed to crown a winner on one seed or one metric, so the
selection basis is checked before `champion_claim_allowed` can be true. Replay
re-executes a recorded configuration and reports whether the metrics came back, so
a performance statement in a report can be traced to a run that reproduces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    default_ml_store,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.evaluation import fold_summary_for_run
from enzyme_x.ml_operations.semantics import (
    ML_OPERATIONS_VERSION,
    DataProvenance,
    SelectionBasis,
    data_provenance,
    provenance_note,
    summarise_folds,
)
from enzyme_x.reproducibility.bundle import build_run_bundle

REPLAY_TOLERANCE = 1e-6
PRIMARY_METRIC_ORDER: tuple[str, ...] = ("rmse", "mae", "r2", "spearman")


def _metric_direction(value: float | None, metric: str) -> str:
    if value is None:
        return "unknown"
    lower_better = metric in {"rmse", "mae", "median_absolute_error"}
    return "lower_is_better" if lower_better else "higher_is_better"


def compare_experiments(
    service: Any,
    run_a: str,
    run_b: str,
    *,
    basis: SelectionBasis | Mapping[str, Any] | None = None,
    min_seeds: int = 3,
    baseline_run_id: str | None = None,
) -> OperationOutcome:
    """Compare two runs, gated by protocol equivalence *and* selection adequacy."""
    try:
        comparison = service.compare_runs(run_a, run_b)
        run_a_detail = service.get_run(run_a)
        run_b_detail = service.get_run(run_b)
    except EnzymeXError as exc:
        return unavailable(
            "experiment.compare",
            str(exc),
            hints=["inspect both run ids first; a comparison needs two recorded runs"],
            parameters={"run_a": run_a, "run_b": run_b},
        )
    resolved_basis = (
        basis
        if isinstance(basis, SelectionBasis)
        else SelectionBasis.model_validate(basis)
        if basis is not None
        else SelectionBasis(
            seeds=sorted(
                {
                    int(seed)
                    for seed in (run_a_detail.get("seed"), run_b_detail.get("seed"))
                    if seed is not None
                }
            ),
            metrics=[
                metric for metric in PRIMARY_METRIC_ORDER if _has_metric(run_a_detail, metric)
            ],
            baseline_run_id=baseline_run_id,
        )
    )
    if baseline_run_id and not resolved_basis.baseline_run_id:
        resolved_basis = resolved_basis.model_copy(update={"baseline_run_id": baseline_run_id})
    violations = _basis_violations(resolved_basis, min_seeds=min_seeds)
    metrics_a = run_a_detail.get("oof_metrics") or {}
    metrics_b = run_b_detail.get("oof_metrics") or {}
    deltas: dict[str, Any] = {}
    for metric in PRIMARY_METRIC_ORDER:
        value_a = metrics_a.get(metric)
        value_b = metrics_b.get(metric)
        if value_a is None or value_b is None:
            continue
        deltas[metric] = {
            "run_a": float(value_a),
            "run_b": float(value_b),
            "delta_b_minus_a": float(value_b) - float(value_a),
            "direction": _metric_direction(float(value_a), metric),
        }
    best_by_metric = {
        metric: (
            "run_b"
            if (
                entry["delta_b_minus_a"] < 0
                if entry["direction"] == "lower_is_better"
                else entry["delta_b_minus_a"] > 0
            )
            else "run_a"
        )
        for metric, entry in deltas.items()
    }
    warnings = list(violations)
    if len(set(best_by_metric.values())) > 1:
        warnings.append(
            "the two runs do not agree across metrics; reporting the metric that favours one "
            "run is exactly the selection error this gate exists to stop"
        )
    provenance = data_provenance(
        is_synthetic=(run_a_detail.get("is_synthetic") and run_b_detail.get("is_synthetic"))
    )
    if run_a_detail.get("is_synthetic") != run_b_detail.get("is_synthetic"):
        provenance = DataProvenance.MIXED
        warnings.append("one run used synthetic data and the other did not; not comparable")
    if provenance is DataProvenance.SYNTHETIC_FIXTURE:
        warnings.append(provenance_note(provenance))
    champion_allowed = bool(comparison.get("champion_promotion_allowed")) and not violations
    return outcome(
        "experiment.compare",
        result={
            "comparison": comparison,
            "comparable": bool(comparison.get("comparable")),
            "differences": comparison.get("differences"),
            "deltas": deltas,
            "best_by_metric": best_by_metric,
            "seed_basis": resolved_basis.seeds,
            "metric_basis": resolved_basis.normalised_metrics(),
            "baseline_run_id": resolved_basis.baseline_run_id,
            "selection_violations": violations,
            "champion_claim_allowed": champion_allowed,
            "fold_summaries": {
                "run_a": fold_summary_for_run(service, run_a),
                "run_b": fold_summary_for_run(service, run_b),
            },
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=OperationStatus.OK if champion_allowed else OperationStatus.PARTIAL,
        warnings=warnings,
        parameters={"run_a": run_a, "run_b": run_b, "min_seeds": min_seeds},
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[run_a, run_b],
        checksums={
            "run_a_artifact": str(run_a_detail.get("artifact_checksum") or ""),
            "run_b_artifact": str(run_b_detail.get("artifact_checksum") or ""),
        },
        limitations=[
            "a comparison is only meaningful when the protocols are equivalent; the "
            "equivalence checks are reported, not assumed",
            "with fewer seeds than required the difference cannot be separated from seed noise",
            "the locked test is not consulted by this comparison",
        ],
        provenance={
            "data_provenance": provenance.value,
            "seeds": resolved_basis.seeds,
            "metrics": resolved_basis.normalised_metrics(),
        },
    )


def _has_metric(detail: Mapping[str, Any], metric: str) -> bool:
    return (detail.get("oof_metrics") or {}).get(metric) is not None


def _basis_violations(basis: SelectionBasis, *, min_seeds: int) -> list[str]:
    from enzyme_x.ml_operations.semantics import selection_violations

    return selection_violations(basis, min_seeds=min_seeds, min_metrics=2)


def replay_experiment(service: Any, run_id: str) -> OperationOutcome:
    """Re-execute a recorded run exactly, and say whether the metrics returned."""
    try:
        original = service.get_run(run_id)
    except EnzymeXError as exc:
        return unavailable(
            "experiment.replay",
            str(exc),
            hints=["inspect the run before replaying it"],
            parameters={"run_id": run_id},
        )
    try:
        replay = service.replay_run(run_id)
    except EnzymeXError as exc:
        return failed(
            "experiment.replay",
            f"replay refused: {exc}",
            parameters={"run_id": run_id},
        )
    payload = replay.get("result") or {}
    replayed_runs = [item for item in payload.get("runs") or [] if isinstance(item, dict)]
    replayed = replayed_runs[0] if replayed_runs else {}
    replay_id = str(replayed.get("id") or replay.get("replayed_run_id") or "")
    original_metrics = original.get("oof_metrics") or {}
    replay_metrics = replayed.get("oof_metrics") or {}
    deltas: dict[str, Any] = {}
    reproduced = True
    for metric, value in original_metrics.items():
        if not isinstance(value, (int, float)):
            continue
        new_value = replay_metrics.get(metric)
        if not isinstance(new_value, (int, float)):
            reproduced = False
            deltas[metric] = {"original": value, "replay": None, "match": False}
            continue
        difference = float(new_value) - float(value)
        match = abs(difference) <= REPLAY_TOLERANCE * max(1.0, abs(float(value)))
        reproduced = reproduced and match
        deltas[metric] = {
            "original": float(value),
            "replay": float(new_value),
            "difference": difference,
            "match": match,
        }
    warnings: list[str] = []
    if not reproduced:
        warnings.append(
            "the replay did not reproduce the recorded metrics; treat the original number as "
            "unverified until the cause is understood"
        )
    replay_status = payload.get("status") or replayed.get("status")
    if replay_status not in (None, "completed"):
        warnings.append(f"replayed run status is {replay_status!r}")
    if not replayed_runs:
        warnings.append("the replay produced no new run record")
    provenance = data_provenance(is_synthetic=bool(original.get("is_synthetic")))
    return outcome(
        "experiment.replay",
        result={
            "run_id": run_id,
            "replay_run_id": replay_id,
            "original_metrics": original_metrics,
            "replay_metrics": replay_metrics,
            "metric_deltas": deltas,
            "reproduced": reproduced,
            "tolerance": REPLAY_TOLERANCE,
            "replay_status": replay_status,
            "recorded_dataset_checksum": replay.get("recorded_dataset_checksum"),
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=OperationStatus.OK if reproduced else OperationStatus.PARTIAL,
        warnings=warnings,
        parameters={"run_id": run_id},
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[run_id, replay_id] if replay_id else [run_id],
        checksums={
            "original_artifact": str(original.get("artifact_checksum") or ""),
            "replay_artifact": str(replayed.get("artifact_checksum") or ""),
        },
        limitations=[
            "replay reproduces on the same dataset version; a changed dataset checksum is "
            "refused rather than replayed",
            "identical metrics show determinism, not correctness",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_id": original.get("dataset_id"),
            "seed": original.get("seed"),
        },
    )


def export_report(
    service: Any,
    run_ids: Sequence[str],
    *,
    title: str = "ml experiment report",
    include_bundles: bool = True,
    include_selection_basis: SelectionBasis | Mapping[str, Any] | None = None,
    notes: str = "",
) -> OperationOutcome:
    """Assemble a persistent report (and reproducibility bundles) for a set of runs."""
    if not run_ids:
        return unavailable(
            "report.export",
            "no run ids were supplied",
            hints=["inspect and compare runs first, then export the ones you will cite"],
        )
    runs: list[dict[str, Any]] = []
    manifests: dict[str, Any] = {}
    bundles: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    warnings: list[str] = []
    synthetic_flags: set[bool] = set()
    for run_id in run_ids:
        try:
            detail = service.get_run(run_id)
        except EnzymeXError as exc:
            return unavailable(
                "report.export",
                f"run {run_id!r} could not be read: {exc}",
                parameters={"run_ids": list(run_ids)},
            )
        synthetic_flags.add(bool(detail.get("is_synthetic")))
        runs.append(
            {
                "run_id": detail.get("id"),
                "run_key": detail.get("run_key"),
                "target_key": detail.get("target_key"),
                "dataset_id": detail.get("dataset_id"),
                "model_key": detail.get("model_key"),
                "feature_config_id": detail.get("feature_config_id"),
                "split_strategy": detail.get("split_strategy"),
                "target_transform": detail.get("target_transform"),
                "seed": detail.get("seed"),
                "status": detail.get("status"),
                "oof_metrics": detail.get("oof_metrics"),
                "fold_summary": detail.get("fold_summary"),
                "locked_test_metrics": detail.get("locked_test_metrics"),
                "artifact_checksum": detail.get("artifact_checksum"),
                "created_at": detail.get("created_at"),
            }
        )
        try:
            manifests[run_id] = service.experiment_manifest(run_id)
        except EnzymeXError as exc:  # pragma: no cover - defensive
            warnings.append(f"manifest unavailable for {run_id}: {exc}")
        folds = (detail.get("split_summary") or {}).get("fold_metrics") or []
        metrics[run_id] = [
            item.model_dump(mode="json")
            for item in summarise_folds([fold for fold in folds if isinstance(fold, dict)])
        ]
        if include_bundles:
            try:
                bundles[run_id] = build_run_bundle(service.session, service.settings, run_id)
            except EnzymeXError as exc:
                warnings.append(f"bundle unavailable for {run_id}: {exc}")
    if len(synthetic_flags) > 1:
        provenance = DataProvenance.MIXED
        warnings.append("the report mixes synthetic and real runs; keep them separated")
    elif synthetic_flags == {True}:
        provenance = DataProvenance.SYNTHETIC_FIXTURE
        warnings.append(provenance_note(provenance))
    else:
        provenance = DataProvenance.REAL_EXPERIMENTAL
    basis = (
        include_selection_basis
        if isinstance(include_selection_basis, SelectionBasis)
        else SelectionBasis.model_validate(include_selection_basis)
        if include_selection_basis is not None
        else None
    )
    limitations = [
        "the report restates recorded runs; it does not re-evaluate them",
        "every performance statement must cite a run id from this report",
        "bundles reference artefacts by checksum; verify before trusting a copied file",
    ]
    report = {
        "operation": "report.export",
        "title": title,
        "ml_operations_version": ML_OPERATIONS_VERSION,
        "run_ids": list(run_ids),
        "runs": runs,
        "metric_summaries": metrics,
        "manifests": manifests,
        "bundles": bundles,
        "selection_basis": basis.model_dump(mode="json") if basis else None,
        "guarded_selection": basis is not None,
        "data_provenance": provenance.value,
        "provenance_note": provenance_note(provenance),
        "notes": notes,
        "warnings": warnings,
        "limitations": limitations,
    }
    handle = default_ml_store(service.settings).write_json(
        report,
        kind="ml",
        name=f"report-{run_ids[0][:8]}-{len(run_ids)}",
        description="ml experiment report",
    )
    return outcome(
        "report.export",
        result={
            "title": title,
            "run_ids": list(run_ids),
            "metric_summaries": metrics,
            "manifests": manifests,
            "bundles": bundles,
            "selection_basis": report["selection_basis"],
            "guarded_selection": report["guarded_selection"],
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
            "notes": notes,
        },
        status=OperationStatus.OK,
        warnings=warnings,
        artifacts=[handle],
        parameters={
            "run_ids": list(run_ids),
            "include_bundles": include_bundles,
            "title": title,
        },
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=list(run_ids),
        checksums={"report_checksum": handle.checksum},
        limitations=limitations,
        provenance={
            "data_provenance": provenance.value,
            "report_checksum": handle.checksum,
        },
    )


def champion_state(service: Any, target_key: str) -> OperationOutcome:
    """The currently promoted model for a target, with its provenance."""
    champion = service.champion(target_key)
    if champion is None:
        return unavailable(
            "model.champion",
            f"no champion is registered for target {target_key!r}",
            hints=["compare runs and promote a model through the prediction service"],
            parameters={"target_key": target_key},
        )
    return outcome(
        "model.champion",
        result={"target_key": target_key, "champion": champion},
        status=OperationStatus.OK,
        parameters={"target_key": target_key},
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[str(champion.get("id"))] if champion.get("id") else [],
        limitations=[
            "a champion is the latest promoted model, not a claim of state-of-the-art",
        ],
        provenance={"ml_operations_version": ML_OPERATIONS_VERSION},
    )


__all__ = [
    "PRIMARY_METRIC_ORDER",
    "REPLAY_TOLERANCE",
    "champion_state",
    "compare_experiments",
    "export_report",
    "replay_experiment",
]
