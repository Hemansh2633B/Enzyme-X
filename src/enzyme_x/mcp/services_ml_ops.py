"""Canonical service bindings for the scientific-ML MCP tools.

Each function builds the :class:`MlOperationsService` from the call context and
delegates. Two rules match the protein server:

* the operation envelope travels intact, with tool-internal paths replaced by
  ``enzyme-x://artifact/<name>`` references;
* a refusal is explicit. A budget breach, missing approval or locked-test denial comes
  back as a ``failed`` outcome naming the reason — never as a silent success and never
  as an exception the client has to decode.

The training tool deserves a note: it does not accept a target definition, a
threshold or an eligibility flag. Those fields are frozen configuration, and a request
that supplies them fails schema validation before any work happens.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.harness.tools import ArgsModel
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.ml_operations.budget import MlBudget
from enzyme_x.ml_operations.envelope import (
    OperationOutcome,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.runs import Approval, ApprovedTrainingConfig
from enzyme_x.ml_operations.semantics import (
    ML_OPERATIONS_VERSION,
    MlError,
    SelectionBasis,
)
from enzyme_x.ml_operations.service import MlOperationsService

SPLIT_STRATEGY_PATTERN = "^(sequence_cluster|protein|publication|chronological|random)$"


# ---------------------------------------------------------------------------
# argument models
# ---------------------------------------------------------------------------


class MlEmptyArgs(ArgsModel):
    pass


class MlTargetArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)


class MlDatasetArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)


class MlVersionArgs(ArgsModel):
    dataset_id: str | None = Field(default=None, max_length=64)
    target_key: str | None = Field(default=None, max_length=100)


class MlRunArgs(ArgsModel):
    run_id: str = Field(min_length=1, max_length=64)


class MlRunsArgs(ArgsModel):
    target_key: str | None = Field(default=None, max_length=100)
    limit: int = Field(default=25, ge=1, le=200)


class MlLeakageArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)
    strategy: str = Field(default="sequence_cluster", pattern=SPLIT_STRATEGY_PATTERN)
    n_splits: int = Field(default=5, ge=2, le=10)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


class MlMatrixArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)
    blocks: list[str] | None = Field(default=None, max_length=4)


class MlAblationArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)
    config_ids: list[str] | None = Field(default=None, max_length=12)
    max_configs: int = Field(default=6, ge=1, le=12)


class MlDomainArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)
    candidates: list[dict[str, Any]] | None = Field(
        default=None,
        max_length=50,
        description=(
            "Candidate feature dicts using assembled column names (cond_*, desc_*, struct_*); "
            "pass an embedding vector under __embedding__."
        ),
    )


class MlTrainingConfigArgs(ArgsModel):
    """The approved configuration an agent may request.

    There is deliberately no field for a threshold, target definition or eligibility
    rule: those are deployment configuration and a request cannot move them.
    """

    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str = Field(min_length=1, max_length=64)
    model_keys: list[str] = Field(min_length=1, max_length=12)
    feature_config_ids: list[str] = Field(min_length=1, max_length=12)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44], max_length=8)
    split_strategy: str = Field(default="sequence_cluster", pattern=SPLIT_STRATEGY_PATTERN)
    target_transform: str = Field(default="identity", pattern="^(identity|log1p)$")
    n_splits: int = Field(default=5, ge=2, le=10)
    alpha: float = Field(default=0.1, gt=0.0, lt=1.0)
    purpose: str = Field(default="", max_length=500)


class MlTrainingPlanArgs(MlTrainingConfigArgs):
    pass


class MlTrainingExecuteArgs(MlTrainingConfigArgs):
    approval_reviewer: str | None = Field(default=None, max_length=120)
    approval_reference: str | None = Field(default=None, max_length=200)
    approval_rationale: str = Field(default="", max_length=500)
    locked_test_protocol: dict[str, Any] | None = Field(
        default=None,
        description=(
            "A frozen protocol returned by ml.locked_test_freeze. Supplying it asks for the "
            "locked test to be evaluated; the deployment switch must also be on."
        ),
    )
    locked_test_checksum: str | None = Field(default=None, max_length=64)


class MlCompareArgs(ArgsModel):
    run_a: str = Field(min_length=1, max_length=64)
    run_b: str = Field(min_length=1, max_length=64)
    seeds: list[int] = Field(default_factory=list, max_length=8)
    metrics: list[str] = Field(default_factory=list, max_length=6)
    baseline_run_id: str | None = Field(default=None, max_length=64)


class MlReplayArgs(ArgsModel):
    run_id: str = Field(min_length=1, max_length=64)


class MlExportArgs(ArgsModel):
    run_ids: list[str] = Field(min_length=1, max_length=20)
    title: str = Field(default="ml experiment report", max_length=200)
    include_bundles: bool = True
    seeds: list[int] = Field(default_factory=list, max_length=8)
    metrics: list[str] = Field(default_factory=list, max_length=6)
    baseline_run_id: str | None = Field(default=None, max_length=64)
    notes: str = Field(default="", max_length=1000)


class MlFreezeArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str = Field(min_length=1, max_length=64)
    model_keys: list[str] = Field(min_length=1, max_length=12)
    feature_config_ids: list[str] = Field(min_length=1, max_length=12)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    n_splits: int = Field(default=5, ge=2, le=10)
    locked_test_fraction: float = Field(default=0.2, gt=0.0, lt=0.6)
    split_strategy: str = Field(default="sequence_cluster", pattern=SPLIT_STRATEGY_PATTERN)
    notes: str = Field(default="", max_length=500)


class MlPlanArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)
    max_experiments: int = Field(default=4, ge=1, le=12)
    strategy: str = Field(default="sequence_cluster", pattern=SPLIT_STRATEGY_PATTERN)


class MlLoopArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)
    dataset_id: str | None = Field(default=None, max_length=64)
    run_ids: list[str] = Field(default_factory=list, max_length=20)
    seeds: list[int] = Field(default_factory=list, max_length=8)
    metrics: list[str] = Field(default_factory=list, max_length=6)
    baseline_run_id: str | None = Field(default=None, max_length=64)
    hypothesis: str = Field(default="", max_length=500)


class MlBenchmarkArgs(ArgsModel):
    target_key: str = Field(default="tpa_release", max_length=100)
    strategies: list[str] | None = Field(default=None, max_length=8)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44], max_length=8)
    rounds: int = Field(default=4, ge=1, le=12)
    batch_size: int = Field(default=3, ge=1, le=25)


class MlStrategyCompareArgs(ArgsModel):
    target_key: str | None = Field(default=None, max_length=100)
    benchmark_id: str | None = Field(default=None, max_length=64)


class MlPrioritiseArgs(ArgsModel):
    target_key: str | None = Field(default=None, max_length=100)
    strategy: str = Field(default="combined", max_length=40)
    batch_size: int = Field(default=10, ge=1, le=50)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    cost_budget: float | None = Field(default=None, ge=0.0)


class MlHistoryArgs(ArgsModel):
    limit: int = Field(default=20, ge=1, le=100)


class MlChampionArgs(ArgsModel):
    target_key: str = Field(min_length=1, max_length=100)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _service(ctx: McpCallContext) -> MlOperationsService:
    return MlOperationsService(ctx.require_db(), settings=ctx.settings)


def _public_artifact(item: dict[str, Any]) -> dict[str, Any]:
    """Keep the verifiable reference, drop the deployment path."""
    uri = str(item.get("uri") or item.get("path") or "")
    name = Path(uri).name if uri else ""
    public = dict(item)
    if name:
        public["uri"] = f"enzyme-x://artifact/{name}"
        public["name"] = name
    public.pop("path", None)
    return public


def _payload(result: OperationOutcome) -> dict[str, Any]:
    payload = result.to_payload()
    payload["artifacts"] = [_public_artifact(item) for item in payload.get("artifacts") or []]
    return payload


def _guarded(
    operation: str, call: Any, *, parameters: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Run an operation, turning a guard refusal into a failed outcome with its reason."""
    try:
        result = call()
    except MlError as exc:
        return _payload(
            failed(
                operation,
                f"{exc.reason}: {exc} (the request was refused; nothing was trained or written)",
                parameters=parameters or {},
            )
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as an explicit failure
        return _payload(
            failed(operation, f"{type(exc).__name__}: {exc}", parameters=parameters or {})
        )
    return _payload(result)


def _config(args: MlTrainingConfigArgs) -> ApprovedTrainingConfig:
    return ApprovedTrainingConfig(
        target_key=args.target_key,
        dataset_id=args.dataset_id,
        model_keys=list(args.model_keys),
        feature_config_ids=list(args.feature_config_ids),
        seeds=list(args.seeds),
        split_strategy=args.split_strategy,
        target_transform=args.target_transform,
        n_splits=args.n_splits,
        alpha=args.alpha,
        purpose=args.purpose,
    )


def _basis(
    seeds: list[int], metrics: list[str], baseline_run_id: str | None
) -> SelectionBasis | None:
    if not seeds and not metrics and not baseline_run_id:
        return None
    return SelectionBasis(seeds=list(seeds), metrics=list(metrics), baseline_run_id=baseline_run_id)


# ---------------------------------------------------------------------------
# read tools
# ---------------------------------------------------------------------------


def ml_budget(_: MlEmptyArgs, ctx: McpCallContext) -> dict[str, Any]:
    """The configured ML budget and the locked-test switch, as an outcome."""
    budget = MlBudget.from_settings(ctx.settings)
    return _payload(
        outcome(
            "ml.budget",
            result={
                "budget": budget.describe(),
                "locked_test_enabled": bool(getattr(ctx.settings, "ml_locked_test_enabled", False)),
                "operations_dir_configured": bool(ctx.settings.ml_operations_dir),
                "ml_operations_version": ML_OPERATIONS_VERSION,
            },
            limitations=[
                "budgets are configuration; an agent cannot raise them from a request",
                "locked-test evaluation is off unless an operator enabled it",
            ],
        )
    )


def ml_dataset_eligibility(args: MlTargetArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "dataset.eligibility_audit",
        lambda: _service(ctx).dataset_eligibility_audit(args.target_key),
        parameters={"target_key": args.target_key},
    )


def ml_dataset_version(args: MlVersionArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "dataset.version",
        lambda: _service(ctx).dataset_version(
            dataset_id=args.dataset_id, target_key=args.target_key
        ),
        parameters={"dataset_id": args.dataset_id, "target_key": args.target_key},
    )


def ml_training_catalogue(args: MlVersionArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "training.catalogue",
        lambda: _service(ctx).training_catalogue(target_key=args.target_key),
        parameters={"target_key": args.target_key},
    )


def ml_runs(args: MlRunsArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "run.list",
        lambda: _service(ctx).runs(target_key=args.target_key, limit=args.limit),
        parameters={"target_key": args.target_key, "limit": args.limit},
    )


def ml_run(args: MlRunArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "run.inspect", lambda: _service(ctx).run(args.run_id), parameters={"run_id": args.run_id}
    )


def ml_leakage_audit(args: MlLeakageArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "cv.leakage_audit",
        lambda: _service(ctx).leakage_audit(
            args.target_key,
            dataset_id=args.dataset_id,
            strategy=args.strategy,
            n_splits=args.n_splits,
            seed=args.seed,
        ),
        parameters={"target_key": args.target_key, "strategy": args.strategy},
    )


def ml_uncertainty(args: MlRunArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "uncertainty.audit",
        lambda: _service(ctx).uncertainty(args.run_id),
        parameters={"run_id": args.run_id},
    )


def ml_domain(args: MlDomainArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "domain.assess",
        lambda: _service(ctx).domain(
            args.target_key, dataset_id=args.dataset_id, candidates=args.candidates
        ),
        parameters={"target_key": args.target_key, "dataset_id": args.dataset_id},
    )


def ml_compare(args: MlCompareArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "experiment.compare",
        lambda: _service(ctx).compare(
            args.run_a,
            args.run_b,
            basis=_basis(args.seeds, args.metrics, args.baseline_run_id),
            baseline_run_id=args.baseline_run_id,
        ),
        parameters={"run_a": args.run_a, "run_b": args.run_b},
    )


def ml_planner(args: MlPlanArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "planner.plan",
        lambda: _service(ctx).plan(
            args.target_key,
            dataset_id=args.dataset_id,
            max_experiments=args.max_experiments,
            strategy=args.strategy,
        ),
        parameters={"target_key": args.target_key, "max_experiments": args.max_experiments},
    )


def ml_research_loop(args: MlLoopArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "workflow.research_loop",
        lambda: _service(ctx).research_loop(
            args.target_key,
            dataset_id=args.dataset_id,
            run_ids=args.run_ids,
            basis=_basis(args.seeds, args.metrics, args.baseline_run_id),
            hypothesis=args.hypothesis,
        ),
        parameters={"target_key": args.target_key, "run_ids": args.run_ids},
    )


def ml_champion(args: MlChampionArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "model.champion",
        lambda: _service(ctx).champion(args.target_key),
        parameters={"target_key": args.target_key},
    )


def ml_strategy_compare(args: MlStrategyCompareArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "active_learning.compare",
        lambda: _service(ctx).compare_strategies(
            target_key=args.target_key, benchmark_id=args.benchmark_id
        ),
        parameters={"target_key": args.target_key, "benchmark_id": args.benchmark_id},
    )


def ml_acquisition_history(args: MlHistoryArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "active_learning.history",
        lambda: _service(ctx).acquisition_history(limit=args.limit),
        parameters={"limit": args.limit},
    )


# ---------------------------------------------------------------------------
# compute tools
# ---------------------------------------------------------------------------


def ml_matrix_build(args: MlMatrixArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "matrix.build",
        lambda: _service(ctx).build_matrix(
            args.target_key, dataset_id=args.dataset_id, blocks=args.blocks
        ),
        parameters={"target_key": args.target_key, "dataset_id": args.dataset_id},
    )


def ml_feature_ablations(args: MlAblationArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "matrix.ablations",
        lambda: _service(ctx).feature_ablations(
            args.target_key,
            dataset_id=args.dataset_id,
            config_ids=args.config_ids,
            max_configs=args.max_configs,
        ),
        parameters={"target_key": args.target_key},
    )


def ml_training_plan(args: MlTrainingPlanArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "training.plan",
        lambda: _service(ctx).plan_training(_config(args).model_dump(mode="json")),
        parameters={"target_key": args.target_key, "dataset_id": args.dataset_id},
    )


def ml_training_execute(args: MlTrainingExecuteArgs, ctx: McpCallContext) -> dict[str, Any]:
    """Execute an approved configuration; refusals are outcomes, not exceptions."""
    approval = None
    if args.approval_reviewer and args.approval_reference:
        approval = Approval(
            reviewer=args.approval_reviewer,
            reference=args.approval_reference,
            rationale=args.approval_rationale,
        )
    return _guarded(
        "training.execute",
        lambda: _service(ctx).execute_training(
            _config(args).model_dump(mode="json"),
            approval=approval,
            locked_test_protocol=args.locked_test_protocol,
            locked_test_checksum=args.locked_test_checksum,
        ),
        parameters={
            "target_key": args.target_key,
            "dataset_id": args.dataset_id,
            "seeds": list(args.seeds),
            "locked_test_requested": args.locked_test_protocol is not None,
        },
    )


def ml_locked_test_freeze(args: MlFreezeArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "locked_test.freeze",
        lambda: _service(ctx).freeze_locked_test_protocol(
            args.target_key,
            dataset_id=args.dataset_id,
            model_keys=list(args.model_keys),
            feature_config_ids=list(args.feature_config_ids),
            seed=args.seed,
            n_splits=args.n_splits,
            locked_test_fraction=args.locked_test_fraction,
            split_strategy=args.split_strategy,
            notes=args.notes,
        ),
        parameters={"target_key": args.target_key, "dataset_id": args.dataset_id},
    )


def ml_experiment_replay(args: MlReplayArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "experiment.replay",
        lambda: _service(ctx).replay(args.run_id),
        parameters={"run_id": args.run_id},
    )


def ml_report_export(args: MlExportArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "report.export",
        lambda: _service(ctx).export(
            args.run_ids,
            title=args.title,
            include_bundles=args.include_bundles,
            basis=_basis(args.seeds, args.metrics, args.baseline_run_id),
            notes=args.notes,
        ),
        parameters={"run_ids": args.run_ids, "include_bundles": args.include_bundles},
    )


def ml_active_learning_benchmark(args: MlBenchmarkArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "active_learning.benchmark",
        lambda: _service(ctx).retrospective_benchmark(
            target_key=args.target_key,
            strategies=args.strategies,
            seeds=tuple(args.seeds),
            rounds=args.rounds,
            batch_size=args.batch_size,
        ),
        parameters={"target_key": args.target_key, "rounds": args.rounds},
    )


def ml_prioritise(args: MlPrioritiseArgs, ctx: McpCallContext) -> dict[str, Any]:
    return _guarded(
        "active_learning.prioritise",
        lambda: _service(ctx).prioritise(
            target_key=args.target_key,
            strategy=args.strategy,
            batch_size=args.batch_size,
            seed=args.seed,
            cost_budget=args.cost_budget,
        ),
        parameters={"target_key": args.target_key, "strategy": args.strategy},
    )


def ml_unavailable(operation: str, message: str) -> dict[str, Any]:
    """An explicit 'not available here' answer with the reason."""
    return _payload(unavailable(operation, message, hints=[message]))


__all__ = [
    "MlAblationArgs",
    "MlEmptyArgs",
    "MlBenchmarkArgs",
    "MlChampionArgs",
    "MlCompareArgs",
    "MlDatasetArgs",
    "MlDomainArgs",
    "MlExportArgs",
    "MlFreezeArgs",
    "MlHistoryArgs",
    "MlLeakageArgs",
    "MlLoopArgs",
    "MlMatrixArgs",
    "MlPlanArgs",
    "MlPrioritiseArgs",
    "MlReplayArgs",
    "MlRunArgs",
    "MlRunsArgs",
    "MlStrategyCompareArgs",
    "MlTargetArgs",
    "MlTrainingConfigArgs",
    "MlTrainingExecuteArgs",
    "MlTrainingPlanArgs",
    "MlVersionArgs",
    "ml_acquisition_history",
    "ml_active_learning_benchmark",
    "ml_budget",
    "ml_champion",
    "ml_compare",
    "ml_dataset_eligibility",
    "ml_dataset_version",
    "ml_domain",
    "ml_experiment_replay",
    "ml_feature_ablations",
    "ml_leakage_audit",
    "ml_locked_test_freeze",
    "ml_matrix_build",
    "ml_planner",
    "ml_prioritise",
    "ml_report_export",
    "ml_research_loop",
    "ml_run",
    "ml_runs",
    "ml_strategy_compare",
    "ml_training_catalogue",
    "ml_training_execute",
    "ml_training_plan",
    "ml_unavailable",
    "ml_uncertainty",
]
