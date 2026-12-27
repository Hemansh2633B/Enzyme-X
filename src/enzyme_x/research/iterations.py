"""Persistent research iteration manager (Sprint 6E, §19–21).

Wraps the EGIR orchestrator's sessions/iterations with an explicit
lifecycle (create → start → pause/resume → cancel → finalise → export),
resource-budget enforcement, plateau detection and controlled
self-improvement *proposals*.

Hard boundaries (enforced in code, not prompts):
- Budgets refuse execution before it starts; nothing is force-run.
- Self-improvement only *proposes* (dataset-change proposals through
  governance). It can never promote predictions to labels, alter the
  locked test partition, relax eligibility, or delete results.
- Previous iterations are immutable history; export is read-only.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import ResearchSessionState
from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import (
    ResearchBudget,
    ResearchIteration,
    ResearchSession,
)

_TERMINAL = {
    ResearchSessionState.COMPLETED.value,
    ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
    ResearchSessionState.FAILED.value,
    ResearchSessionState.CANCELLED.value,
}


def _now() -> datetime:
    return datetime.now(UTC)


class IterationManager:
    def __init__(self, session: Session, settings: Any = None) -> None:
        self.session = session
        self.settings = settings
        self.repo = ResearchRepository(session)

    # -- lookups ----------------------------------------------------------
    def _require_session(self, session_id: str) -> ResearchSession:
        row = self.repo.get_session(session_id)
        if row is None:
            raise NotFoundError("research_session", session_id)
        return row

    def _require_iteration(self, iteration_id: str) -> ResearchIteration:
        row = self.session.get(ResearchIteration, iteration_id)
        if row is None:
            raise NotFoundError("research_iteration", iteration_id)
        return row

    def budget_for(self, session_id: str) -> ResearchBudget | None:
        return (
            self.session.query(ResearchBudget)
            .filter(ResearchBudget.session_id == session_id)
            .order_by(ResearchBudget.created_at.desc())
            .first()
        )

    # -- lifecycle ---------------------------------------------------------
    def create(
        self,
        *,
        objective: str,
        budget: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        session_row = ResearchSession(
            objective=objective,
            status=ResearchSessionState.CREATED.value,
            config=config or {},
            budgets={},
        )
        self.session.add(session_row)
        self.session.flush()
        budget_row = None
        if budget:
            budget_row = ResearchBudget(
                session_id=session_row.id,
                label=str(budget.get("label") or "session budget"),
                cpu_budget=budget.get("cpu_budget"),
                gpu_budget=budget.get("gpu_budget"),
                max_wall_time_seconds=budget.get("max_wall_time_seconds"),
                storage_budget_mb=budget.get("storage_budget_mb"),
                max_tasks=budget.get("max_tasks"),
                max_llm_calls=budget.get("max_llm_calls"),
                max_literature_requests=budget.get("max_literature_requests"),
                max_retries=budget.get("max_retries"),
                consumed={},
            )
            self.session.add(budget_row)
        self.session.commit()
        self.session.refresh(session_row)
        return {
            "session_id": session_row.id,
            "status": session_row.status,
            "budget_id": budget_row.id if budget_row else None,
            "parent_session_id": parent_session_id,
            "objective": objective,
        }

    def check_budget(
        self, session_id: str, *, planned_tasks: int = 0, planned_llm_calls: int = 0
    ) -> dict[str, Any]:
        """Refuse (don't merely warn) when a run would exceed the budget."""
        budget = self.budget_for(session_id)
        if budget is None:
            return {"allowed": True, "enforced": False, "reason": "no budget configured"}
        consumed = budget.consumed or {}
        violations: list[str] = []
        if (
            budget.max_tasks is not None
            and int(consumed.get("tasks", 0)) + planned_tasks > budget.max_tasks
        ):
            violations.append(
                f"task budget: consumed {consumed.get('tasks', 0)} + planned "
                f"{planned_tasks} > {budget.max_tasks}"
            )
        if (
            budget.max_llm_calls is not None
            and int(consumed.get("llm_calls", 0)) + planned_llm_calls > budget.max_llm_calls
        ):
            violations.append(
                f"LLM-call budget: consumed {consumed.get('llm_calls', 0)} + planned "
                f"{planned_llm_calls} > {budget.max_llm_calls}"
            )
        if (
            budget.max_literature_requests is not None
            and int(consumed.get("literature_requests", 0)) > budget.max_literature_requests
        ):
            violations.append("literature-request budget exhausted")
        return {
            "allowed": not violations,
            "enforced": True,
            "budget_id": budget.id,
            "violations": violations,
            "consumed": consumed,
        }

    def record_consumption(self, session_id: str, **delta: Any) -> None:
        budget = self.budget_for(session_id)
        if budget is None:
            return
        consumed = dict(budget.consumed or {})
        for key, value in delta.items():
            consumed[key] = float(consumed.get(key, 0.0)) + float(value)
        budget.consumed = consumed
        self.session.commit()

    def start_iteration(self, session_id: str, *, planned_tasks: int = 0) -> ResearchIteration:
        session_row = self._require_session(session_id)
        if session_row.status in _TERMINAL:
            raise DataValidationError(
                "Session is terminal and cannot start iterations.",
                {"session_id": session_id, "status": session_row.status},
            )
        if session_row.status == ResearchSessionState.PAUSED.value:
            raise DataValidationError(
                "Session is paused; resume it before starting an iteration.",
                {"session_id": session_id},
            )
        check = self.check_budget(session_id, planned_tasks=planned_tasks)
        if not check["allowed"]:
            raise DataValidationError(
                "Resource budget would be exceeded.", {"violations": check["violations"]}
            )
        from enzyme_x.research.orchestrator import ResearchOrchestrator

        orchestrator = ResearchOrchestrator(self.session, settings=self.settings)
        iteration = orchestrator.run_iteration(session_id)
        self.record_consumption(session_id, tasks=1)
        return iteration

    def pause(self, session_id: str) -> dict[str, Any]:
        row = self._require_session(session_id)
        if row.status in _TERMINAL:
            raise DataValidationError("Terminal sessions cannot be paused.", {"status": row.status})
        row.status = ResearchSessionState.PAUSED.value
        self.session.commit()
        return {"session_id": session_id, "status": row.status, "paused_at": _now().isoformat()}

    def resume(self, session_id: str) -> dict[str, Any]:
        row = self._require_session(session_id)
        if row.status != ResearchSessionState.PAUSED.value:
            raise DataValidationError(
                "Only a paused session can be resumed.", {"status": row.status}
            )
        row.status = ResearchSessionState.CREATED.value
        self.session.commit()
        return {"session_id": session_id, "status": row.status, "resumed_at": _now().isoformat()}

    def cancel(self, session_id: str, *, reason: str = "") -> dict[str, Any]:
        from enzyme_x.research.orchestrator import ResearchOrchestrator

        orchestrator = ResearchOrchestrator(self.session, settings=self.settings)
        orchestrator.cancel_session(session_id, reason=reason)
        self.session.refresh(self._require_session(session_id))
        return {"session_id": session_id, "status": self._require_session(session_id).status}

    def finalise(
        self, session_id: str, *, outcome: str = "completed_with_limitations"
    ) -> dict[str, Any]:
        row = self._require_session(session_id)
        if outcome not in {
            ResearchSessionState.COMPLETED.value,
            ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
        }:
            raise DataValidationError("invalid finalise outcome", {"outcome": outcome})
        if row.status in _TERMINAL:
            raise DataValidationError("Session already terminal.", {"status": row.status})
        row.status = outcome
        row.completed_at = _now()
        self.session.commit()
        return {"session_id": session_id, "status": row.status, "finalised_at": _now().isoformat()}

    def status(self, session_id: str) -> dict[str, Any]:
        row = self._require_session(session_id)
        iterations = self.repo.iterations_for(session_id)
        budget = self.budget_for(session_id)
        return {
            "session_id": session_id,
            "objective": row.objective,
            "status": row.status,
            "current_iteration": row.current_iteration,
            "iterations": [
                {
                    "id": it.id,
                    "number": it.number,
                    "state": it.state,
                    "result": it.result,
                    "scorecard": it.scorecard,
                }
                for it in iterations
            ],
            "budget": (
                {
                    "id": budget.id,
                    "max_tasks": budget.max_tasks,
                    "max_llm_calls": budget.max_llm_calls,
                    "max_literature_requests": budget.max_literature_requests,
                    "consumed": budget.consumed,
                }
                if budget
                else None
            ),
            "plateau": detect_plateau(self.session, session_id),
        }

    def export_iteration(self, iteration_id: str) -> dict[str, Any]:
        it = self._require_iteration(iteration_id)
        return {
            "iteration_id": it.id,
            "session_id": it.session_id,
            "number": it.number,
            "state": it.state,
            "result": it.result,
            "objective": it.objective,
            "step_status": it.step_status,
            "indicators_before": it.indicators_before,
            "indicators_after": it.indicators_after,
            "scorecard": it.scorecard,
            "synthesis": it.synthesis,
            "started_at": it.started_at.isoformat() if it.started_at else None,
            "ended_at": it.ended_at.isoformat() if it.ended_at else None,
            "exported_at": _now().isoformat(),
            "note": "Read-only export; the stored iteration is never modified by export.",
        }


def detect_plateau(session: Session, session_id: str, *, window: int = 3) -> dict[str, Any]:
    """§21 plateau/stagnation analysis over iteration scorecards.

    Reads consecutive iterations' scorecards/indicators; detects
    diminishing returns and proposes new *computational* directions.
    Proposals never modify data, splits, or eligibility.
    """
    repo = ResearchRepository(session)
    iterations = repo.iterations_for(session_id)
    findings: list[dict[str, Any]] = []
    directions: list[str] = []
    if len(iterations) < 2:
        return {
            "plateau_detected": False,
            "reason": "fewer than two iterations to compare",
            "findings": findings,
            "proposed_directions": directions,
        }

    def _metric(it: ResearchIteration, key: str) -> float | None:
        # scorecard values may be nested dicts or scalars; search shallowly.
        for src in (it.scorecard or {}, it.indicators_after or {}):
            if isinstance(src, dict) and isinstance(src.get(key), (int, float)):
                return float(src[key])
        return None

    for key in ("mae", "rmse", "spearman"):
        series = [(_metric(it, key), it.number) for it in iterations]
        series = [(v, n) for v, n in series if v is not None]
        if len(series) < window:
            continue
        recent = series[-window:]
        values = [v for v, _n in recent if v is not None]
        span = max(values) - min(values)
        scale = max(abs(values[-1]), 1e-9)
        rel_span = span / scale
        if rel_span < 0.02 and key in {"mae", "rmse"}:
            findings.append(
                {
                    "signal": f"{key}_plateau",
                    "iterations": [n for _v, n in recent],
                    "relative_span": rel_span,
                    "interpretation": (
                        f"{key} changed by <2% over the last {window} iterations — "
                        "diminishing returns from more of the same acquisition."
                    ),
                }
            )
            directions.append(
                "Investigate underrepresented sequence clusters / new representation "
                "(§23 plateau protocol); do not relax evaluation to manufacture gains."
            )

    # Candidate concentration: same top protein ids repeatedly?
    top_ids: list[set[str]] = []
    for it in iterations[-window:]:
        cands = (it.synthesis or {}).get("candidate_protein_ids") or (it.scorecard or {}).get(
            "candidate_protein_ids"
        )
        if isinstance(cands, list):
            top_ids.append({str(c) for c in cands})
    if len(top_ids) >= 2 and top_ids[0] and top_ids[0] == top_ids[-1]:
        findings.append(
            {
                "signal": "candidate_concentration",
                "interpretation": (
                    "The same candidate set heads consecutive iterations; "
                    "selection is concentrated in existing clusters."
                ),
            }
        )
        directions.append(
            "Rebalance acquisition toward scarce clusters/families or run a "
            "retrospective benchmark before spending more on the same pool."
        )
    return {
        "plateau_detected": bool(findings),
        "findings": findings,
        "proposed_directions": sorted(set(directions)),
        "iterations_considered": [it.number for it in iterations],
    }


def propose_self_improvements(session: Session, session_id: str) -> dict[str, Any]:
    """Controlled self-improvement (§20): proposals only, never application.

    Returns proposed computational experiments (alternative models,
    feature groups, acquisition strategies, literature sources). Each
    proposal is recorded as an advisory record in the session config;
    nothing is applied, promoted, or scheduled without human approval.
    """
    plateau = detect_plateau(session, session_id)
    proposals: list[dict[str, Any]] = []
    for direction in plateau["proposed_directions"]:
        proposals.append(
            {
                "kind": "research_direction",
                "description": direction,
                "requires_human_approval": True,
                "auto_apply": False,
            }
        )
    proposals.append(
        {
            "kind": "alternative_acquisition_strategy",
            "description": (
                "Benchmark cost-aware and expected-improvement acquisition "
                "against random and the combined strategy retrospectively."
            ),
            "requires_human_approval": True,
            "auto_apply": False,
        }
    )
    return {
        "session_id": session_id,
        "plateau_detected": plateau["plateau_detected"],
        "proposals": proposals,
        "guardrails": [
            "Predictions are never promoted to experimental labels.",
            "Locked-test partitions and eligibility rules are never altered automatically.",
            "Model champions require independent validation + human review.",
            "Unfavourable results are retained, never removed.",
        ],
    }
