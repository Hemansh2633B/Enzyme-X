"""Operator-facing service for autonomous research workflows.

There is **no second session lifecycle here**. A workflow session is an EGIR
``research_sessions`` row: created by :meth:`ResearchOrchestrator.create_session`, run by
:meth:`ResearchOrchestrator.run`, paused/resumed by :class:`IterationManager`, cancelled by
``cancel_session``, compared with :func:`enzyme_x.research.comparison.compare_iterations` and
reported with :func:`enzyme_x.research.report.build_report`. This service adds the workflow
block to the session config, exposes the dossier, and adds the one operation EGIR did not
have: recording a named human approval and resuming the iteration that stopped for it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.enums import ResearchSessionState
from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import ResearchIteration, ResearchSession
from enzyme_x.research.governance import record_decision
from enzyme_x.research.iterations import IterationManager
from enzyme_x.workflow import catalog
from enzyme_x.workflow.contracts import Dossier
from enzyme_x.workflow.dossier import (
    dossier_files,
    load_dossier,
    refusal,
)
from enzyme_x.workflow.runner import workflow_config
from enzyme_x.workflow.semantics import (
    ApprovalKind,
    ProtectedConstraintError,
    StopReason,
    WorkflowStage,
    WorkflowType,
)


def _now() -> datetime:
    return datetime.now(UTC)


class ResearchWorkflowService:
    """Create, run, pause, approve, resume, compare and report workflow sessions."""

    def __init__(
        self,
        db: Session,
        settings: Settings | None = None,
        *,
        searcher: Any = None,
        workforce: Any = None,
        gateway: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.repo = ResearchRepository(db)
        self.searcher = searcher
        self.workforce = workforce
        self.gateway = gateway

    # -- construction helpers ---------------------------------------------
    def _orchestrator(self) -> Any:
        # Imported here: the orchestrator imports ``enzyme_x.workflow.semantics``, so a
        # module-level import would be circular.
        from enzyme_x.research.orchestrator import ResearchOrchestrator

        orchestrator = ResearchOrchestrator(self.db, settings=self.settings, searcher=self.searcher)
        components: dict[str, Any] = {}
        if self.workforce is not None:
            components["workforce"] = self.workforce
        if self.gateway is not None:
            components["gateway"] = self.gateway
        if self.searcher is not None:
            components["searcher"] = self.searcher
        orchestrator.workflow_components = components
        return orchestrator

    def _manager(self) -> IterationManager:
        return IterationManager(self.db, settings=self.settings)

    def _require(self, session_id: str) -> ResearchSession:
        row = self.repo.get_session(session_id)
        if row is None:
            raise NotFoundError("research_session", session_id)
        return row

    @property
    def dossier_root(self) -> Path:
        return Path(self.settings.workflow_path) / "dossiers"

    # -- catalogue --------------------------------------------------------
    def workflows(self) -> dict[str, Any]:
        return {
            "count": len(catalog.catalog()),
            "items": [item.model_dump(mode="json") for item in catalog.catalog_view()],
            "default": catalog.default_workflow().key.value,
            "note": (
                "a workflow is a declared pipeline: stages, required inputs, roles, approvals "
                "and success criteria are code, not prompt text"
            ),
        }

    # -- lifecycle --------------------------------------------------------
    def create_session(
        self,
        objective: str,
        *,
        workflow: WorkflowType | str | None = None,
        approver: str | None = None,
        approvals: dict[str, str] | None = None,
        inputs: dict[str, Any] | None = None,
        budget: dict[str, Any] | None = None,
        llm_enabled: bool = False,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Create an EGIR session whose config names the workflow to run."""

        definition = catalog.definition(workflow or self.settings.workflow_default)
        block: dict[str, Any] = {"type": definition.key.value, "enabled": True}
        if approver:
            block["approver"] = approver
        if approvals:
            block["approvals"] = dict(approvals)
        if inputs:
            block["inputs"] = dict(inputs)
        if budget:
            block["budget"] = dict(budget)
        for key, value in (inputs or {}).items():
            if key in {"protein", "dataset", "target", "workload", "items"}:
                block[key] = value
        session_row = self._orchestrator().create_session(
            objective,
            config={"enabled": llm_enabled, "workflow": block},
            correlation_id=correlation_id,
        )
        record_decision(
            self.db,
            session_id=session_row.id,
            decision_type="workflow_created",
            actor=approver or "operator",
            rationale=f"workflow {definition.key.value} selected for this session",
            metadata={
                "workflow": definition.key.value,
                "stages": [stage.value for stage in definition.stages],
                "approvals": [kind.value for kind in definition.approvals],
                "approver": approver,
            },
        )
        self.db.commit()
        return {
            "session_id": session_row.id,
            "objective": session_row.objective,
            "status": session_row.status,
            "workflow": definition.key.value,
            "stages": [stage.value for stage in definition.stages],
            "requires": list(definition.requires),
            "approvals": [kind.value for kind in definition.approvals],
            "budget": dict(session_row.budgets or {}),
        }

    def run(self, session_id: str, *, max_iterations: int | None = None) -> dict[str, Any]:
        """Run (or continue) the session through the EGIR orchestrator."""

        row = self._require(session_id)
        if row.status == ResearchSessionState.PAUSED.value:
            raise DataValidationError(
                "Session is paused; resume it (which also runs it) instead of running it.",
                {"session_id": session_id},
            )
        orchestrator = self._orchestrator()
        finished = orchestrator.run(session_id, max_iterations=max_iterations)
        return self.status(finished.id)

    def pause(self, session_id: str) -> dict[str, Any]:
        self._require(session_id)
        return self._manager().pause(session_id)

    def resume(
        self,
        session_id: str,
        *,
        approvals: dict[str, str] | None = None,
        max_iterations: int | None = None,
        run: bool = True,
    ) -> dict[str, Any]:
        """Resume a paused session, optionally recording new approvals first."""

        row = self._require(session_id)
        granted: list[dict[str, Any]] = []
        if approvals:
            for kind, approver in approvals.items():
                granted.append(self.grant_approval(session_id, kind=kind, approver=approver))
        row = self._require(session_id)
        if row.status == ResearchSessionState.PAUSED.value:
            self._manager().resume(session_id)
        elif row.status in {
            ResearchSessionState.COMPLETED.value,
            ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
        }:
            if not granted:
                raise DataValidationError(
                    "the session completed; only an approval can reopen it for another iteration",
                    {"session_id": session_id, "status": row.status},
                )
            self._reopen_after_approval(row)
        elif row.status not in {
            ResearchSessionState.CREATED.value,
            ResearchSessionState.INITIALIZING.value,
        }:
            raise DataValidationError(
                "only a paused or approval-blocked session can be resumed",
                {"session_id": session_id, "status": row.status},
            )
        if not run:
            return {"session_id": session_id, "status": self._require(session_id).status}
        result = self.run(session_id, max_iterations=max_iterations)
        result["approvals_recorded"] = granted
        return result

    def cancel(self, session_id: str, *, reason: str = "") -> dict[str, Any]:
        self._require(session_id)
        row = self._orchestrator().cancel_session(session_id, reason=reason)
        return {"session_id": row.id, "status": row.status, "reason": row.termination_reason}

    # -- approvals --------------------------------------------------------
    def grant_approval(self, session_id: str, *, kind: str, approver: str) -> dict[str, Any]:
        """Record a named human approval and re-open the stages that waited for it."""

        if not approver.strip():
            raise DataValidationError("an approval requires a named human approver")
        try:
            approval_kind = ApprovalKind(kind)
        except ValueError as exc:
            raise DataValidationError(
                f"unknown approval kind {kind!r}; use one of "
                f"{[item.value for item in ApprovalKind]}"
            ) from exc
        if approval_kind in {ApprovalKind.RUN, ApprovalKind.MEMORY}:
            raise DataValidationError(
                f"{approval_kind.value} approval is recorded by the operation that needs it, "
                "not by the workflow service"
            )
        row = self._require(session_id)
        config = dict(row.config or {})
        workflow = dict(config.get("workflow") or {})
        if not workflow:
            raise DataValidationError(
                "this session does not run a workflow, so it has nothing to approve",
                {"session_id": session_id},
            )
        approvals = dict(workflow.get("approvals") or {})
        approvals[approval_kind.value] = approver
        workflow["approvals"] = approvals
        config["workflow"] = workflow
        row.config = config
        self.db.commit()
        reopened = self._reopen_stages(row, from_stage=WorkflowStage.APPROVAL)
        record_decision(
            self.db,
            session_id=session_id,
            decision_type=f"workflow_approval:{approval_kind.value}",
            actor=approver,
            rationale=(
                f"operator approved {approval_kind.value} for this session; "
                f"{len(reopened)} stage(s) re-opened"
            ),
            metadata={"reopened_stages": reopened},
        )
        self.db.commit()
        return {
            "session_id": session_id,
            "kind": approval_kind.value,
            "approved_by": approver,
            "reopened_stages": reopened,
        }

    def _reopen_stages(self, row: ResearchSession, *, from_stage: WorkflowStage) -> list[str]:
        """Clear the stored results of a stage and everything after it, for the last iteration."""

        iterations = self.repo.iterations_for(row.id)
        if not iterations:
            return []
        iteration = iterations[-1]
        definition = catalog.definition(
            workflow_config(row).get("type") or self.settings.workflow_default
        )
        names = [stage.value for stage in definition.stages]
        try:
            start = names.index(from_stage.value)
        except ValueError:
            start = 0
        steps = dict(iteration.step_status or {})
        reopened: list[str] = []
        for name in names[start:]:
            if steps.pop(name, None) is not None:
                reopened.append(name)
            steps.pop(f"{name}_result", None)
        state = dict(steps.get("workflow") or {})
        state.pop("stop_reason", None)
        state.pop("decision", None)
        state.pop("approval_missing", None)
        state.pop("approvals", None)
        steps["workflow"] = state
        iteration.step_status = steps
        if reopened:
            iteration.result = None
        self.db.commit()
        return reopened

    def _reopen_after_approval(self, row: ResearchSession) -> None:
        """A stopped session may take one more iteration now that the approval exists."""

        row.status = ResearchSessionState.CREATED.value
        row.termination_reason = None
        row.completed_at = None
        self.db.commit()

    # -- reads ------------------------------------------------------------
    def status(self, session_id: str) -> dict[str, Any]:
        row = self._require(session_id)
        summary = self._orchestrator().session_summary(session_id)
        iterations = self.repo.iterations_for(session_id)
        latest = iterations[-1] if iterations else None
        state = dict((latest.step_status or {}).get("workflow") or {}) if latest else {}
        return {
            "session": summary,
            "workflow": {
                "type": state.get("type"),
                "iteration": latest.number if latest else None,
                "stage_status": state.get("stage_status") or {},
                "stop_reason": state.get("stop_reason"),
                "decision": state.get("decision"),
                "progress": state.get("progress"),
                "budget": state.get("budget"),
                "usage": state.get("usage"),
                "approvals": state.get("approvals"),
                "approval_missing": state.get("approval_missing"),
                "workforce_run_id": state.get("workforce_run_id"),
                "dossier_id": state.get("dossier_id"),
                "dossier_checksum": state.get("dossier_checksum"),
                "dossiers": dossier_files(self.dossier_root, session_id),
            },
            "status": row.status,
        }

    def dossiers(self, session_id: str) -> dict[str, Any]:
        self._require(session_id)
        return {
            "session_id": session_id,
            "items": dossier_files(self.dossier_root, session_id),
            "root": str(self.dossier_root),
        }

    def dossier(self, session_id: str, *, iteration: int | None = None) -> Dossier:
        row = self._require(session_id)
        iterations = self.repo.iterations_for(session_id)
        if not iterations:
            raise NotFoundError("research_dossier", session_id)
        number = iteration if iteration is not None else int(iterations[-1].number)
        path = self.dossier_root / row.id / f"iteration-{number:02d}.json"
        if not path.exists():
            raise NotFoundError("research_dossier", f"{session_id}#iteration-{number}")
        return load_dossier(path)

    def report(self, session_id: str, *, include_dossier: bool = True) -> dict[str, Any]:
        """The EGIR report plus the workflow block and (optionally) the dossier."""

        from enzyme_x.research.report import build_report

        self._require(session_id)
        report = build_report(self.db, session_id=session_id)
        status = self.status(session_id)
        report["workflow"] = status["workflow"]
        report["session_status"] = status["status"]
        if include_dossier:
            try:
                dossier = self.dossier(session_id)
            except NotFoundError as exc:
                report["dossier"] = {"available": False, "reason": str(exc)}
            else:
                report["dossier"] = {
                    "available": True,
                    "dossier": dossier.model_dump(mode="json"),
                    "verified": dossier.verify(),
                }
        else:
            report["dossier"] = {"available": False, "reason": "not requested"}
        return report

    def compare(
        self,
        session_a: str,
        session_b: str,
        *,
        iteration_a: str | None = None,
        iteration_b: str | None = None,
    ) -> dict[str, Any]:
        """Compare two sessions (or two iterations) with the EGIR comparison engine."""

        from enzyme_x.research.comparison import compare_iterations

        def latest(session_id: str, explicit: str | None) -> str:
            self._require(session_id)
            if explicit:
                return explicit
            iterations = self.repo.iterations_for(session_id)
            if not iterations:
                raise NotFoundError("research_iteration", f"{session_id}#latest")
            return iterations[-1].id

        payload = compare_iterations(
            self.db,
            latest(session_a, iteration_a),
            latest(session_b, iteration_b),
        )
        payload["workflow"] = {
            "left": self.status(session_a)["workflow"],
            "right": self.status(session_b)["workflow"],
        }
        payload["note"] = (
            "a better scorecard is not the same as better science: compare stop reasons and "
            "evidence counts, not only the deltas"
        )
        return payload

    # -- workflow-state helpers -------------------------------------------
    def stage_ledger(self, session_id: str, *, iteration: int | None = None) -> dict[str, Any]:
        """Every stage of one iteration with its status, for observing delegated work."""

        self._require(session_id)
        iterations = self.repo.iterations_for(session_id)
        if not iterations:
            return {"session_id": session_id, "iteration": None, "stages": []}
        number = iteration if iteration is not None else int(iterations[-1].number)
        row = next((item for item in iterations if int(item.number) == number), None)
        if row is None:
            raise NotFoundError("research_iteration", f"{session_id}#iteration-{number}")
        steps = dict(row.step_status or {})
        definition = catalog.definition(
            workflow_config(self._require(session_id)).get("type") or self.settings.workflow_default
        )
        stages: list[dict[str, Any]] = []
        for stage in definition.stages:
            result = steps.get(f"{stage.value}_result") or {}
            stages.append(
                {
                    "stage": stage.value,
                    "status": steps.get(stage.value),
                    "summary": result.get("summary"),
                    "blocked_reason": result.get("blocked_reason"),
                    "error": result.get("error"),
                }
            )
        return {
            "session_id": session_id,
            "iteration": number,
            "workflow": definition.key.value,
            "stages": stages,
            "state": steps.get("workflow") or {},
        }


def available_stop_reasons() -> list[str]:
    return [item.value for item in StopReason]


def refusal_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, ProtectedConstraintError):
        return {"refused": True, **refusal(exc)}
    return refusal(exc)


def summarize_iterations(iterations: list[ResearchIteration]) -> list[dict[str, Any]]:
    return [
        {
            "number": item.number,
            "state": item.state,
            "result": item.result,
            "stop_reason": ((item.step_status or {}).get("workflow") or {}).get("stop_reason"),
        }
        for item in iterations
    ]
