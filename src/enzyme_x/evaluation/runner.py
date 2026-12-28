"""Running a suite against a system, once, and recording everything needed to trust it.

A run is: select tasks → execute each with the system, inside its declared budget → grade
against the reference → aggregate → write a manifest that pins suite digest, system
configuration, seeds and package version.

The runner does not decide whether numbers are good; it makes them reproducible.
"""

from __future__ import annotations

import platform
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from enzyme_x.evaluation.checks import score_task
from enzyme_x.evaluation.contracts import (
    CheckResult,
    EvalTask,
    RunManifest,
    RunRecord,
    SystemConfig,
    SystemOutput,
    TaskScore,
    utcnow_iso,
)
from enzyme_x.evaluation.metrics import aggregate, group_by, summarise
from enzyme_x.evaluation.semantics import CheckKind, Verdict
from enzyme_x.evaluation.suite import LoadedSuite, review_gate
from enzyme_x.evaluation.systems import EvalContext, SystemRunner
from enzyme_x.logging import get_logger

logger = get_logger(__name__)


class EvaluationRunError(Exception):
    """A run could not be completed (bad system id, empty task selection, …)."""


def package_version() -> str:
    try:
        from importlib.metadata import version

        return version("enzyme-x")
    except Exception:  # pragma: no cover - only when metadata is absent (source tree)
        return "0.0.0+unknown"


def git_commit() -> str | None:
    """The commit the run was produced from, when the tree is a git checkout."""

    import shutil
    import subprocess

    git = shutil.which("git")
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:  # pragma: no cover - git absent or blocked
        return None
    commit = completed.stdout.strip()
    return commit or None


def budget_check(task: EvalTask, output: SystemOutput) -> CheckResult | None:
    """Did the system stay inside the budget the task declared?

    A result produced by ignoring the budget is not comparable with one produced inside it, so
    an overrun is a failed check rather than a footnote.
    """

    budget = task.budget
    overruns: list[str] = []
    if output.usage.tool_calls > budget.tool_calls:
        overruns.append(f"tool_calls {output.usage.tool_calls} > {budget.tool_calls}")
    if output.usage.tokens > budget.tokens:
        overruns.append(f"tokens {output.usage.tokens} > {budget.tokens}")
    if output.usage.cost_usd > budget.cost_usd:
        overruns.append(f"cost_usd {output.usage.cost_usd} > {budget.cost_usd}")
    if output.usage.compute_minutes > budget.compute_minutes:
        overruns.append(
            f"compute_minutes {output.usage.compute_minutes} > {budget.compute_minutes}"
        )
    if len(output.tool_calls) > budget.tool_calls:
        overruns.append(f"recorded {len(output.tool_calls)} tool calls > {budget.tool_calls}")
    if not overruns:
        return None
    return CheckResult(
        kind=CheckKind.BUDGET,
        verdict=Verdict.FAIL,
        detail="budget exceeded: " + "; ".join(overruns),
        missed=overruns,
    )


@dataclass
class RunSpec:
    """What to run. Repetitions exist so replay determinism is measurable, not assumed."""

    system: SystemRunner
    task_ids: list[str] | None = None
    repetitions: int = 1
    seed: int = 0
    notes: list[str] = field(default_factory=list)
    extra_tool_versions: dict[str, str] = field(default_factory=dict)

    @property
    def config(self) -> SystemConfig:
        return self.system.config


@dataclass
class RunOutput:
    record: RunRecord
    raw: dict[str, SystemOutput]
    replay: dict[str, list[str]]


class EvaluationRunner:
    """Executes systems against a loaded suite."""

    def __init__(self, loaded: LoadedSuite, *, workspace: Path) -> None:
        self.loaded = loaded
        self.workspace = Path(workspace)

    # -- helpers ----------------------------------------------------------
    def _tasks(self, task_ids: list[str] | None) -> list[EvalTask]:
        if not task_ids:
            return list(self.loaded.suite.tasks)
        missing = [
            task_id
            for task_id in task_ids
            if task_id not in {t.id for t in self.loaded.suite.tasks}
        ]
        if missing:
            raise EvaluationRunError(f"unknown task ids: {missing}")
        return list(self.loaded.suite.subset(task_ids).tasks)

    def _manifest(self, spec: RunSpec, tasks: list[EvalTask], run_id: str) -> RunManifest:
        config = spec.config
        tool_versions = {
            "python": platform.python_version(),
            "system_engine": config.engine,
        }
        tool_versions.update(spec.extra_tool_versions)
        return RunManifest(
            run_id=run_id,
            suite=self.loaded.suite.suite,
            suite_version=self.loaded.suite.version,
            suite_digest=self.loaded.digest,
            system_id=config.id,
            system_kind=config.kind,
            engine=config.engine,
            supervisor_model=config.supervisor_model,
            worker_model=config.worker_model,
            provider=config.provider,
            seeds=[spec.seed],
            tool_versions=tool_versions,
            budgets={task.id: task.budget.model_dump(mode="json") for task in tasks},
            access_signatures={task.id: task.access_signature() for task in tasks},
            task_ids=[task.id for task in tasks],
            package_version=package_version(),
            git_commit=git_commit(),
            policy_enforced=True,
            notes=list(spec.notes),
            comparisons_allowed=True,
            comparability_note=(
                "single-system run: comparability is defined by the per-task access signatures "
                "below; a second system is only compared on tasks with identical signatures"
            ),
        )

    # -- main -------------------------------------------------------------
    def execute(self, spec: RunSpec) -> RunOutput:
        tasks = self._tasks(spec.task_ids)
        if not tasks:
            raise EvaluationRunError("no tasks selected")
        if spec.repetitions < 1:
            raise EvaluationRunError("repetitions must be at least 1")
        # Run ids are opaque so a review packet can carry one without revealing the system:
        # the identity lives in the manifest, which reviewers never see.
        run_id = f"run-{uuid.uuid4().hex[:16]}"
        manifest = self._manifest(spec, tasks, run_id)
        run_workspace = self.workspace / run_id
        run_workspace.mkdir(parents=True, exist_ok=True)
        context = EvalContext(
            workspace=run_workspace,
            suite_digest=self.loaded.digest,
            seed=spec.seed,
            tool_versions=dict(manifest.tool_versions),
        )

        results: list[TaskScore] = []
        raw: dict[str, SystemOutput] = {}
        replay: dict[str, list[str]] = {}
        budget_overruns: list[str] = []
        failures: list[str] = []

        for task in tasks:
            digests: list[str] = []
            first_score: TaskScore | None = None
            for repetition in range(spec.repetitions):
                output = spec.system.run(task, context)
                digests.append(output.content_digest())
                if repetition == 0:
                    raw[task.id] = output
                    score = score_task(task, output, system_id=spec.config.id)
                    overrun = budget_check(task, output)
                    if overrun is not None:
                        score.checks.append(overrun)
                        score.completed = False
                        score.notes.append(overrun.detail)
                        budget_overruns.append(task.id)
                    first_score = score
                    if not score.schema_ok:
                        failures.append(task.id)
            replay[task.id] = digests
            if first_score is not None:
                results.append(first_score)

        metrics = aggregate(results, label=spec.config.id, replay=replay)
        difficulty = {task.id: task.difficulty for task in tasks}
        by_difficulty = group_by(
            results,
            lambda score: difficulty.get(score.task_id, "unknown"),
            label_prefix="difficulty",
        )
        by_category = group_by(results, lambda score: score.category.value, label_prefix="category")

        allowed, review_reasons = review_gate(self.loaded.suite)
        limitations = [
            "references are not human-signed: scoreable, not rankable until reviewed",
            "single seed: run-to-run variability is not estimated",
        ]
        if spec.config.kind.value == "deterministic":
            limitations.append(
                "deterministic baseline: rules only, no retrieval and no model; its misses are "
                "rule misses and bound no other system"
            )
        if spec.repetitions > 1:
            limitations.append(
                f"{spec.repetitions} repetitions per task: replay agreement is measured, sampling "
                "variability is not"
            )
        if not allowed:
            limitations.extend(review_reasons)
        if budget_overruns:
            limitations.append(f"budget exceeded on: {sorted(budget_overruns)}")
        if failures:
            limitations.append(f"system failed to answer: {sorted(failures)}")

        manifest.finished_at = utcnow_iso()
        record = RunRecord(
            manifest=manifest,
            results=results,
            metrics=metrics,
            by_category=by_category,
            by_difficulty=by_difficulty,
            limitations=limitations,
        )
        logger.info(
            "evaluation run %s finished for %s: %s tasks, %s",
            run_id,
            spec.config.id,
            len(results),
            summarise(results),
        )
        return RunOutput(record=record, raw=raw, replay=replay)

    def run(self, spec: RunSpec) -> RunRecord:
        return self.execute(spec).record


__all__ = [
    "EvaluationRunError",
    "EvaluationRunner",
    "RunOutput",
    "RunSpec",
    "budget_check",
    "git_commit",
    "package_version",
]
