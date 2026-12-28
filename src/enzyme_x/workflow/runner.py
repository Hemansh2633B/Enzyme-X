"""Drive one EGIR iteration through a declared workflow.

The runner is called *by* :class:`enzyme_x.research.orchestrator.ResearchOrchestrator` when
a session's config names a workflow. EGIR stays the state authority: the runner writes stage
results into the iteration's ``step_status`` (the same mechanism the Phase 4 steps use),
commits EGIR tasks and events, mirrors budget consumption into the EGIR budget ledger, and
returns a scorecard plus a stop decision for EGIR to finalise.

Two properties matter more than anything else here:

**Resumability.** A stage whose ``step_status`` entry is ``completed`` is not re-run; its
stored result is reloaded. Work inside a stage is idempotent anyway (query dedup, claim
dedup, workforce idempotency ledger), so a crash between the write and the commit costs at
most a repeated tool call.

**Honest stops.** Budget refusal, a missing approval, no evidence, repeated failures and a
plateau each end the iteration with a typed :class:`StopReason`, and the completed work is
kept. Nothing is retried silently and nothing is relaxed to keep the loop alive.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from enzyme_x.core.enums import ResearchTaskStatus
from enzyme_x.database.research_models import ResearchIteration, ResearchSession, ResearchTask
from enzyme_x.workflow import catalog, stages
from enzyme_x.workflow.budget import BudgetTracker, budget_from_settings
from enzyme_x.workflow.contracts import (
    BudgetUsage,
    IterationBudget,
    IterationDecision,
    ProgressRecord,
    StopCriteria,
)
from enzyme_x.workflow.semantics import (
    PROTECTED_CONSTRAINTS,
    BudgetRefusedError,
    IterationVerdict,
    ProtectedConstraintError,
    ScopeError,
    StageFailure,
    StageStatus,
    StopReason,
    WorkflowStage,
    WorkflowType,
)
from enzyme_x.workflow.stages import STAGE_FUNCTIONS, StageContext, build_scope

#: Session-config keys the runner understands (everything else is refused).
WORKFLOW_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "workflow",
        "approver",
        "approvals",
        "inputs",
        "budget",
        "protein",
        "dataset",
        "target",
        "workload",
        "items",
        "enabled",
        "stop_criteria",
    }
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class WorkflowConfigError(ProtectedConstraintError):
    """The workflow configuration is not one the runner accepts."""

    reason = "workflow_config"


def workflow_config(session_row: ResearchSession) -> dict[str, Any]:
    """The validated workflow block of a session's config (empty when unused)."""

    raw = (session_row.config or {}).get("workflow")
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise WorkflowConfigError("config.workflow must be an object")
    unknown = sorted(set(raw) - WORKFLOW_CONFIG_KEYS)
    if unknown:
        raise WorkflowConfigError(
            f"unknown workflow option(s) {unknown}; accepted: {sorted(WORKFLOW_CONFIG_KEYS)}"
        )
    relaxations = sorted(set(raw) & PROTECTED_CONSTRAINTS)
    if relaxations:
        raise WorkflowConfigError(
            f"{relaxations} are scientific constraints and cannot be set through a workflow"
        )
    return dict(raw)


def workflow_type(session_row: ResearchSession, default: str | None = None) -> WorkflowType | None:
    config = workflow_config(session_row)
    raw = config.get("type") or config.get("workflow") or default
    if not raw:
        return None
    return catalog.definition(str(raw)).key


class _TaskRecorder:
    """Create and finish EGIR ``research_tasks`` rows for the stages."""

    def __init__(
        self, orchestrator: Any, session_row: ResearchSession, iteration: ResearchIteration
    ):
        self.orchestrator = orchestrator
        self.session_row = session_row
        self.iteration = iteration

    def __call__(
        self,
        role: str,
        task_type: str,
        title: str,
        payload: dict[str, Any] | None = None,
    ) -> ResearchTask:
        return self.orchestrator._task(
            self.session_row, self.iteration, role, task_type, title, payload
        )

    def finish(self, task: ResearchTask, result: dict[str, Any]) -> None:
        self.orchestrator._finish_task(task, result)

    def fail(self, task: ResearchTask, error: str) -> None:
        task.status = ResearchTaskStatus.FAILED.value
        task.error = error[:500]
        task.finished_at = _utcnow()
        self.orchestrator.session.flush()


class WorkflowIterationRunner:
    """Run one iteration of a declared workflow, resumably."""

    def __init__(
        self,
        orchestrator: Any,
        *,
        searcher: Any = None,
        workforce: Any = None,
        gateway: Any = None,
        approver: str | None = None,
        approvals: dict[str, str] | None = None,
        inputs: dict[str, Any] | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.db = orchestrator.session
        self.settings = orchestrator.settings
        self.searcher = searcher or orchestrator.searcher
        self.workforce = workforce if workforce is not None else self._default_workforce()
        self.gateway = gateway if gateway is not None else self._default_gateway()
        self.approver = approver
        self.approvals = dict(approvals or {})
        self.inputs = dict(inputs or {})

    def _default_workforce(self) -> Any:
        from enzyme_x.workforce.service import WorkforceConfig, WorkforceService

        return WorkforceService(WorkforceConfig.from_settings(self.settings))

    def _default_gateway(self) -> Any:
        """No gateway configured means every tool is honestly unavailable."""

        from enzyme_x.workforce.execution import DictToolGateway

        return DictToolGateway({})

    # -- entry point ------------------------------------------------------
    def run(self, session_row: ResearchSession, iteration: ResearchIteration) -> dict[str, Any]:
        config = workflow_config(session_row)
        definition = catalog.definition(
            str(config.get("type") or config.get("workflow") or self._default_type())
        )
        self.approver = self.approver or (config.get("approver") or None)
        self.approvals = {**config.get("approvals", {}), **self.approvals}
        merged_inputs = {**config.get("inputs", {}), **self.inputs}
        for key in ("protein", "dataset", "target", "workload", "items"):
            if config.get(key) not in (None, ""):
                merged_inputs.setdefault(key, config[key])
        self.inputs = merged_inputs

        state = self._load_state(iteration)
        budget = (
            IterationBudget.model_validate(state.get("budget") or {})
            if state.get("budget")
            else budget_from_settings(
                self.settings,
                session_budgets=dict(session_row.budgets or {}),
                overrides=dict(config.get("budget") or {}),
                llm_enabled=bool(session_row.llm_enabled),
            )
        )
        state["budget"] = budget.as_dict()
        tracker = BudgetTracker(
            budget,
            usage=BudgetUsage.model_validate(state.get("usage") or {}),
            on_change=lambda usage: self._on_usage(iteration, state, usage),
        )
        ctx = StageContext(
            db=self.db,
            settings=self.settings,
            session_row=session_row,
            iteration=iteration,
            definition=definition,
            repo=self.orchestrator.repo,
            searcher=self.searcher,
            workforce=self.workforce,
            gateway=self.gateway,
            inputs=self.inputs,
            approver=self.approver,
            approvals=self.approvals,
            state=state,
            outputs={},
            task=_TaskRecorder(self.orchestrator, session_row, iteration),
            event=lambda event_type, payload: self.orchestrator._event(
                session_row.id, iteration.id, event_type, payload
            ),
            charge=tracker.charge,
            history=self._history(session_row, iteration),
        )
        state.setdefault("type", definition.key.value)
        state.setdefault("iteration", int(iteration.number))
        state.setdefault("stage_status", {})
        state.setdefault("stage_failures", {})
        state.setdefault("usage", tracker.usage.as_dict())
        state["budget"] = budget.as_dict()

        scope = self._ensure_scope(ctx, session_row, iteration, definition, config)
        ctx.state["scope"] = scope.model_dump(mode="json")
        self._persist(iteration, state)

        stopped = self._already_stopped(iteration)
        for stage in definition.stages:
            stage_result = self._stored(iteration, stage)
            if stage_result is not None:
                ctx.outputs[stage.value] = stage_result
                state["stage_status"][stage.value] = str(
                    stage_result.get("status") or StageStatus.COMPLETED.value
                )
                continue
            if stopped:
                self._record_stage(
                    iteration,
                    state,
                    stage,
                    {
                        "status": StageStatus.SKIPPED.value,
                        "summary": "not attempted: the iteration already stopped",
                        "blocked_reason": f"stop reason {stopped}",
                    },
                )
                continue
            stage_result = self._run_stage(ctx, stage, tracker)
            ctx.outputs[stage.value] = stage_result
            self._record_stage(iteration, state, stage, stage_result)
            if str(stage_result.get("status")) in {
                StageStatus.FAILED.value,
                StageStatus.UNAVAILABLE.value,
            }:
                state["stage_failures"][stage.value] = str(stage_result.get("status"))
            if stage is WorkflowStage.ITERATION_DECISION:
                stopped = str((stage_result.get("decision") or {}).get("reason") or "") or None
            elif ctx.state.get("stop_reason"):
                stopped = str(ctx.state["stop_reason"])

        card = dict(ctx.state.get("scorecard") or {})
        decision_payload = (ctx.outputs.get(WorkflowStage.ITERATION_DECISION.value) or {}).get(
            "decision"
        )
        decision = (
            IterationDecision.model_validate(decision_payload)
            if decision_payload
            else IterationDecision(
                verdict=IterationVerdict.CONTINUE,
                rationale="the decision stage did not complete; EGIR keeps the iteration record",
            )
        )
        progress_payload = (ctx.outputs.get(WorkflowStage.ITERATION_DECISION.value) or {}).get(
            "progress"
        )
        progress = ProgressRecord.model_validate(progress_payload) if progress_payload else None
        state["decision"] = decision.model_dump(mode="json")
        if progress is not None:
            state["progress"] = progress.model_dump(mode="json")
        if decision.reason is not None:
            state["stop_reason"] = decision.reason.value
        state["updated_at"] = _utcnow().isoformat()
        try:
            state["dossier_final"] = stages.apply_stop_to_dossier(ctx)
        except Exception as exc:  # the dossier must never be silently left stale
            state["dossier_reseal_error"] = f"{type(exc).__name__}: {exc}"
        self._persist(iteration, state)

        iteration.synthesis = {
            "mode": "workflow",
            "workflow": definition.key.value,
            "dossier_id": ctx.state.get("dossier_id"),
            "dossier_checksum": ctx.state.get("dossier_checksum"),
            "dossier_json": ctx.state.get("dossier_json"),
            "workforce_run_id": ctx.state.get("workforce_run_id"),
            "decision": decision.model_dump(mode="json"),
            "progress": progress.model_dump(mode="json") if progress is not None else {},
            "limitations": [
                "deterministic mode: no LLM synthesis was used in this iteration"
                if not session_row.llm_enabled
                else "LLM synthesis, when enabled, remains advisory"
            ],
        }
        self.db.commit()

        retrieval = DiscoveryReportView(self._stored_result(iteration, WorkflowStage.DISCOVERY))
        verification = VerificationView(self._stored_result(iteration, WorkflowStage.VERIFICATION))
        stats: dict[str, Any] = {
            "retrieval": {
                "searches": retrieval.searches_run,
                "new_publications": retrieval.new_publications,
                "candidates_created": verification.candidates_created,
                "candidates_duplicate": verification.candidates_duplicate,
            },
            "workflow": {
                "type": definition.key.value,
                "stop_reason": state.get("stop_reason"),
                "dossier_id": ctx.state.get("dossier_id"),
                "workforce_run_id": ctx.state.get("workforce_run_id"),
                "stage_status": dict(state.get("stage_status") or {}),
                "progress": state.get("progress"),
            },
            "workflow_stop": state.get("stop_reason"),
            "workflow_stop_verdict": decision.verdict.value,
        }
        return {"card": card, "stats": stats, "decision": decision, "progress": progress}

    # -- helpers ----------------------------------------------------------
    def _default_type(self) -> str:
        configured = getattr(self.settings, "workflow_default", None)
        return str(configured or catalog.default_workflow().key.value)

    def _ensure_scope(
        self,
        ctx: StageContext,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        definition: Any,
        config: dict[str, Any],
    ) -> Any:
        stored = (self._load_state(iteration) or {}).get("scope")
        if stored:
            from enzyme_x.workflow.contracts import Scope

            return Scope.model_validate(stored)
        criteria = StopCriteria(
            max_iterations=int(getattr(self.settings, "workflow_max_iterations", 3)),
            max_consecutive_plateau=int(getattr(self.settings, "workflow_plateau_iterations", 2)),
            require_approval=bool(getattr(self.settings, "workflow_require_approval", True)),
            min_verified_evidence=max(
                1, int(getattr(self.settings, "workflow_min_verified_evidence", 1))
            ),
            stop_without_new_evidence_rounds=int(
                getattr(self.settings, "workflow_stop_without_new_evidence", 2)
            ),
            stop_on_repeated_failures=int(
                getattr(self.settings, "workflow_stop_on_repeated_failures", 2)
            ),
        )
        requested = dict(config.get("stop_criteria") or {})
        if requested:
            unknown = sorted(set(requested) - set(StopCriteria.model_fields))
            if unknown:
                raise WorkflowConfigError(f"unknown stop criteria {unknown}")
            if "min_verified_evidence" in requested and int(requested["min_verified_evidence"]) < 1:
                raise WorkflowConfigError(
                    "min_verified_evidence cannot be lowered below 1: a workflow may not "
                    "accept evidence it would otherwise reject"
                )
            if "require_approval" in requested and not bool(requested["require_approval"]):
                raise WorkflowConfigError("require_approval cannot be turned off through a session")
            if "max_iterations" in requested and int(requested["max_iterations"]) > int(
                getattr(self.settings, "workflow_max_iterations", 3)
            ):
                raise WorkflowConfigError(
                    "max_iterations cannot exceed the configured cap "
                    f"({getattr(self.settings, 'workflow_max_iterations', 3)})"
                )
            criteria = criteria.model_copy(update=requested)
        return build_scope(
            objective=session_row.objective,
            definition=definition,
            iteration=int(iteration.number),
            inputs=self.inputs,
            stop_criteria=criteria,
        )

    def _run_stage(
        self, ctx: StageContext, stage: WorkflowStage, tracker: BudgetTracker
    ) -> dict[str, Any]:
        handler = STAGE_FUNCTIONS[stage]
        try:
            tracker.require_time(0.0)
            result = handler(ctx)
        except BudgetRefusedError as exc:
            exhausted = tracker.exhausted() or ["budget"]
            ctx.state["budget_exhausted"] = exhausted
            return {
                "status": StageStatus.BLOCKED.value,
                "summary": f"budget refused before {stage.value}",
                "blocked_reason": str(exc),
            }
        except ScopeError as exc:
            ctx.state["scope_error"] = str(exc)
            ctx.state["stop_reason"] = StopReason.SCOPE_INVALID.value
            return {
                "status": StageStatus.FAILED.value,
                "summary": f"{stage.value} refused: {exc}",
                "error": str(exc),
            }
        except ProtectedConstraintError as exc:
            ctx.state["stop_reason"] = StopReason.SCOPE_INVALID.value
            return {
                "status": StageStatus.FAILED.value,
                "summary": f"{stage.value} refused: {exc}",
                "error": str(exc),
            }
        except Exception as exc:  # noqa: BLE001 - a stage failure is data, not a crash
            failure = StageFailure(stage.value, exc)
            ctx.state.setdefault("stage_errors", {})[stage.value] = str(exc)[:500]
            return {
                "status": StageStatus.FAILED.value,
                "summary": str(failure)[:300],
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        finally:
            tracker.tick()
        return dict(result or {"status": StageStatus.COMPLETED.value})

    def _load_state(self, iteration: ResearchIteration) -> dict[str, Any]:
        steps = dict(iteration.step_status or {})
        state = steps.get("workflow") or {}
        return dict(state) if isinstance(state, dict) else {}

    def _stored(self, iteration: ResearchIteration, stage: WorkflowStage) -> dict[str, Any] | None:
        steps = dict(iteration.step_status or {})
        if steps.get(stage.value) not in {
            StageStatus.COMPLETED.value,
            StageStatus.SKIPPED.value,
            StageStatus.BLOCKED.value,
        }:
            return None
        result = steps.get(f"{stage.value}_result")
        if not isinstance(result, dict):
            return None
        return result

    def _stored_result(self, iteration: ResearchIteration, stage: WorkflowStage) -> dict[str, Any]:
        steps = dict(iteration.step_status or {})
        result = steps.get(f"{stage.value}_result")
        return dict(result) if isinstance(result, dict) else {}

    def _already_stopped(self, iteration: ResearchIteration) -> str | None:
        steps = dict(iteration.step_status or {})
        decision = steps.get(f"{WorkflowStage.ITERATION_DECISION.value}_result") or {}
        if isinstance(decision, dict):
            reason = (decision.get("decision") or {}).get("reason")
            if reason:
                return str(reason)
        return None

    def _record_stage(
        self,
        iteration: ResearchIteration,
        state: dict[str, Any],
        stage: WorkflowStage,
        result: dict[str, Any],
    ) -> None:
        steps = dict(iteration.step_status or {})
        status = str(result.get("status") or StageStatus.COMPLETED.value)
        steps[stage.value] = status
        steps[f"{stage.value}_result"] = _jsonable(result)
        state.setdefault("stage_status", {})[stage.value] = status
        state["updated_at"] = _utcnow().isoformat()
        steps["workflow"] = state
        iteration.step_status = steps
        self.db.commit()

    def _persist(self, iteration: ResearchIteration, state: dict[str, Any]) -> None:
        steps = dict(iteration.step_status or {})
        steps["workflow"] = _jsonable(state)
        iteration.step_status = steps
        self.db.commit()

    def _on_usage(
        self, iteration: ResearchIteration, state: dict[str, Any], usage: BudgetUsage
    ) -> None:
        state["usage"] = usage.as_dict()
        mirrored = dict(state.get("mirrored_usage") or {})
        current = usage.as_dict()
        delta = {
            f"workflow_{key}": round(value - float(mirrored.get(key, 0.0)), 3)
            for key, value in current.items()
            if value - float(mirrored.get(key, 0.0)) > 0
        }
        if delta:
            from enzyme_x.research.iterations import IterationManager

            IterationManager(self.db).record_consumption(iteration.session_id, **delta)
            state["mirrored_usage"] = current
        self._persist(iteration, state)

    def _history(
        self, session_row: ResearchSession, iteration: ResearchIteration
    ) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        for previous in self.orchestrator.repo.iterations_for(session_row.id):
            if int(previous.number) >= int(iteration.number):
                continue
            state = (previous.step_status or {}).get("workflow") or {}
            progress = state.get("progress") if isinstance(state, dict) else None
            if progress:
                history.append(dict(progress))
        return history


class DiscoveryReportView:
    """Read-only view over a stored discovery payload (typed, but tolerant of absence)."""

    def __init__(self, payload: dict[str, Any]) -> None:
        report = payload.get("report") or {}
        self.searches_run = int(report.get("searches_run") or 0)
        self.new_publications = int(report.get("new_publications") or 0)
        self.queries = list(report.get("queries") or [])


class VerificationView:
    def __init__(self, payload: dict[str, Any]) -> None:
        report = payload.get("report") or {}
        self.candidates_created = int(report.get("candidates_created") or 0)
        self.candidates_duplicate = int(report.get("candidates_duplicate") or 0)
        self.verified = int(report.get("verified") or 0)


def _jsonable(payload: Any) -> Any:
    from enzyme_x.harness.serialization import to_jsonable

    return to_jsonable(payload)
