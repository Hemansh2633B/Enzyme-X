"""Persistence helpers for harness execution telemetry.

Deliberately small and scoped: runs, steps and tool invocations only. Scientific
records are written by the canonical services the tools call.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.harness_models import (
    HarnessRun,
    HarnessStep,
    HarnessToolInvocation,
)
from enzyme_x.harness.contracts import (
    HarnessEngine,
    HarnessPlan,
    HarnessRunState,
    Provenance,
    StepExecution,
    StepStatus,
)
from enzyme_x.harness.serialization import sanitize_payload, to_jsonable


def _now() -> datetime:
    return datetime.now(UTC)


class HarnessRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    # -- runs ----------------------------------------------------------------
    def create_run(
        self,
        *,
        session_id: str,
        objective: str,
        engine: HarnessEngine,
        thread_id: str,
        actor: str,
        policy: dict[str, Any],
        budgets: dict[str, Any],
        options: dict[str, Any],
        iteration_id: str | None = None,
        correlation_id: str | None = None,
        checkpoint_store: str = "filesystem",
    ) -> HarnessRun:
        row = HarnessRun(
            session_id=session_id,
            iteration_id=iteration_id,
            objective=objective,
            engine=engine.value,
            state=HarnessRunState.CREATED.value,
            thread_id=thread_id,
            actor=actor,
            policy=policy,
            budgets=budgets,
            budget_usage={},
            options=options,
            plan={},
            limitations=[],
            checkpoint_store=checkpoint_store,
            correlation_id=correlation_id,
        )
        self.session.add(row)
        self.session.commit()
        self.session.refresh(row)
        return row

    def get_run(self, run_id: str) -> HarnessRun:
        row = self.session.get(HarnessRun, run_id)
        if row is None:
            raise NotFoundError("harness_run", run_id)
        return row

    def find_run(self, run_id: str) -> HarnessRun | None:
        return self.session.get(HarnessRun, run_id)

    def list_runs(
        self,
        *,
        session_id: str | None = None,
        state: str | None = None,
        limit: int = 50,
    ) -> list[HarnessRun]:
        stmt = select(HarnessRun).order_by(HarnessRun.created_at.desc())
        if session_id:
            stmt = stmt.where(HarnessRun.session_id == session_id)
        if state:
            stmt = stmt.where(HarnessRun.state == state)
        return list(self.session.scalars(stmt.limit(limit)))

    def plan_of(self, run: HarnessRun) -> HarnessPlan | None:
        payload = run.plan or {}
        return HarnessPlan.model_validate(payload) if payload else None

    # -- steps ---------------------------------------------------------------
    def steps_for(self, run_id: str) -> list[HarnessStep]:
        return list(
            self.session.scalars(
                select(HarnessStep)
                .where(HarnessStep.run_id == run_id)
                .order_by(HarnessStep.step_index, HarnessStep.created_at)
            )
        )

    def step_by_key(self, run_id: str, step_key: str) -> HarnessStep | None:
        return self.session.scalar(
            select(HarnessStep).where(
                HarnessStep.run_id == run_id, HarnessStep.step_key == step_key
            )
        )

    def upsert_step(
        self,
        run_id: str,
        execution: StepExecution,
        *,
        risk: str | None = None,
        arguments: dict[str, Any] | None = None,
        step_index: int = 0,
    ) -> HarnessStep:
        row = self.step_by_key(run_id, execution.step_key)
        if row is None:
            row = HarnessStep(
                run_id=run_id,
                step_key=execution.step_key,
                step_index=step_index,
                tool_name=execution.tool,
                risk=risk,
                arguments=to_jsonable(sanitize_payload(arguments or {})),
            )
            self.session.add(row)
        row.tool_name = execution.tool
        row.status = execution.status.value
        row.attempts = execution.attempts
        row.output_summary = to_jsonable(execution.output_summary)
        row.error = execution.error
        row.error_class = execution.error_class
        row.requirements = list(execution.requirements)
        row.gate = execution.gate.value if execution.gate else None
        row.provenance = (
            execution.provenance.model_dump(mode="json") if execution.provenance else {}
        )
        row.started_at = execution.started_at
        row.finished_at = execution.finished_at
        if risk:
            row.risk = risk
        self.session.flush()
        return row

    def set_approval(
        self,
        run_id: str,
        step_key: str,
        *,
        decision_id: str | None,
        actor: str,
    ) -> HarnessStep:
        row = self.step_by_key(run_id, step_key)
        if row is None:
            raise NotFoundError("harness_step", f"{run_id}/{step_key}")
        row.approval_decision_id = decision_id
        row.approved_by = actor
        row.approved_at = _now()
        self.session.flush()
        return row

    def approved_step_keys(self, run_id: str) -> frozenset[str]:
        rows = self.steps_for(run_id)
        return frozenset(
            row.step_key
            for row in rows
            if row.approval_decision_id or (row.approved_by and row.approved_at)
        )

    def executions_for(self, run_id: str) -> list[StepExecution]:
        executions: list[StepExecution] = []
        for row in self.steps_for(run_id):
            provenance = Provenance.model_validate(row.provenance) if row.provenance else None
            executions.append(
                StepExecution(
                    step_key=row.step_key,
                    tool=row.tool_name,
                    status=StepStatus(row.status),
                    attempts=row.attempts,
                    output_summary=row.output_summary or {},
                    error=row.error,
                    error_class=row.error_class,
                    requirements=list(row.requirements or []),
                    provenance=provenance,
                    gate=row.gate,  # type: ignore[arg-type]
                    started_at=row.started_at,
                    finished_at=row.finished_at,
                )
            )
        return executions

    # -- invocations ---------------------------------------------------------
    def record_invocation(
        self,
        run_id: str,
        invocation: Provenance,
        *,
        step_id: str | None = None,
        status: str = "recorded",
        gate: str | None = None,
        error: str | None = None,
        error_class: str | None = None,
    ) -> HarnessToolInvocation:
        row = HarnessToolInvocation(
            run_id=run_id,
            step_id=step_id,
            execution_id=invocation.execution_id,
            step_key=invocation.step_key,
            tool_name=invocation.tool,
            service=invocation.service,
            service_version=invocation.service_version,
            tool_version=invocation.tool_version,
            status=status,
            gate=gate,
            evidence_class=invocation.evidence_class.value,
            input_checksum=invocation.input_checksum,
            output_checksum=invocation.output_checksum,
            parameters=to_jsonable(sanitize_payload(invocation.parameters)),
            artifacts=[artifact.model_dump(mode="json") for artifact in invocation.artifacts],
            limitations=list(invocation.limitations),
            duration_ms=float(invocation.duration_ms),
            started_at=invocation.started_at,
            finished_at=invocation.finished_at,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def invocations_for(self, run_id: str) -> list[HarnessToolInvocation]:
        return list(
            self.session.scalars(
                select(HarnessToolInvocation)
                .where(HarnessToolInvocation.run_id == run_id)
                .order_by(HarnessToolInvocation.created_at)
            )
        )
