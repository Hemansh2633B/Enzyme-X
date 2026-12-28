"""The workforce service: plan, delegate, execute, critique, reconcile, synthesise.

This is the layer the MCP tools and the CLI call. It owns the run lifecycle and nothing
else: scientific work happens in the scientific services (through the tool gateway), the
critique is deterministic where it can be, and every persisted fact carries a source.

Lifecycle
---------
``plan``      decompose the objective, validate schemas and grants, compute parallel groups.
``run``       create the run, write the DAG, execute group by group, checkpoint after each
              task, then critique, synthesise and critique the synthesis.
``resume``    read the DAG back, re-open only unfinished tasks; completed tasks are never run
              twice and side effects are guarded by the idempotency ledger.
``cancel``    stop starting new work, keep the record of what ran.
``approve_*`` the only way a memory record or a submission becomes approved: a named human
              actor, recorded on the run. No worker has an approval tool.

Checkpoints reuse :class:`enzyme_x.harness.checkpoint.FileCheckpointStore`, so a workforce run
is restartable with the same machinery as a harness run.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.harness.checkpoint import CheckpointStore, FileCheckpointStore, MemoryCheckpointStore
from enzyme_x.harness.contracts import (
    BudgetUsage,
    CheckpointRecord,
    HarnessEngine,
    HarnessRunState,
)
from enzyme_x.workforce.context import build_context
from enzyme_x.workforce.contracts import (
    Delegation,
    MemoryRecordView,
    Resolution,
    SupervisorPlan,
    Synthesis,
    SynthesisClaim,
    TaskNode,
    WorkerBrief,
    WorkerReport,
    WorkforceRun,
)
from enzyme_x.workforce.critique import audit
from enzyme_x.workforce.delegation import (
    delegation,
    plan_parallel_groups,
    validate_plan,
)
from enzyme_x.workforce.execution import (
    BudgetedGateway,
    DeterministicExecutor,
    DictToolGateway,
    WorkerExecutor,
)
from enzyme_x.workforce.idempotency import IdempotencyLedger, make_key, stable_digest
from enzyme_x.workforce.memory import (
    MemoryRecord,
    ProjectMemoryStore,
    RetentionPolicy,
    RunContextStore,
    SkillsLibrary,
    TranscriptEntry,
)
from enzyme_x.workforce.reconcile import EvidenceFact, resolve_run
from enzyme_x.workforce.roster import RoleGrant, RoleSpec, get_role, resolve_grants, roster_view
from enzyme_x.workforce.semantics import (
    CancelledRunError,
    MemoryStatus,
    ReportStatus,
    RunNotFoundError,
    RunState,
    StrictModel,
    TaskState,
    WorkforceRole,
)
from enzyme_x.workforce.tasks import TaskDAG, TaskDAGStore

_TERMINAL = {
    RunState.COMPLETED,
    RunState.COMPLETED_WITH_LIMITATIONS,
    RunState.FAILED,
    RunState.CANCELLED,
}


def _now() -> datetime:
    return datetime.now(UTC)


def _iso() -> str:
    return _now().isoformat()


class WorkforceConfig(StrictModel):
    """Runtime knobs, all sourced from operator settings rather than worker output."""

    project: str = "default"
    directory: Path | None = None
    max_tasks: int = Field(default=12, ge=2, le=32)
    max_workers: int = Field(default=4, ge=1, le=16)
    parallel_limit: int = Field(default=2, ge=1, le=8)
    context_budget_bytes: int = Field(default=24_000, ge=2_000, le=200_000)
    require_approval_for_run: bool = True
    allow_llm: bool = False
    checkpoint_records: int = Field(default=50, ge=2, le=1000)
    retention: RetentionPolicy = Field(default_factory=RetentionPolicy)

    @classmethod
    def from_settings(cls, settings: Any) -> WorkforceConfig:
        directory = getattr(settings, "workforce_path", None) or (
            Path(getattr(settings, "data_dir", Path.cwd())) / "workforce"
        )
        retention = RetentionPolicy(
            allow_delete=bool(getattr(settings, "workforce_memory_allow_delete", False)),
            require_reason=bool(getattr(settings, "workforce_memory_require_reason", True)),
            retention_days=getattr(settings, "workforce_memory_retention_days", None),
            max_records=int(getattr(settings, "workforce_memory_max_records", 5000)),
            low_confidence_threshold=float(
                getattr(settings, "workforce_memory_confidence_threshold", 0.5)
            ),
        )
        return cls(
            project=str(getattr(settings, "workforce_project", "default")),
            directory=Path(directory),
            max_tasks=int(getattr(settings, "workforce_max_tasks", 12)),
            max_workers=int(getattr(settings, "workforce_max_workers", 4)),
            parallel_limit=int(getattr(settings, "workforce_parallel_limit", 2)),
            context_budget_bytes=int(getattr(settings, "workforce_context_max_bytes", 24_000)),
            require_approval_for_run=bool(
                getattr(settings, "workforce_require_approval_for_run", True)
            ),
            allow_llm=bool(getattr(settings, "workforce_allow_llm", False)),
            checkpoint_records=int(getattr(settings, "workforce_checkpoint_records", 50)),
            retention=retention,
        )


class ApprovalRecord(StrictModel):
    kind: str
    target: str
    approved_by: str
    note: str = ""
    run_id: str | None = None
    at: str = Field(default_factory=_iso)


class WorkforceService:
    """Coordinates the eight roles for one objective at a time (many runs may exist)."""

    def __init__(
        self,
        config: WorkforceConfig | None = None,
        *,
        executor: WorkerExecutor | None = None,
        gateway: Any | None = None,
        memory: ProjectMemoryStore | None = None,
        checkpoints: CheckpointStore | None = None,
        skills: SkillsLibrary | None = None,
        registry: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config or WorkforceConfig()
        root = self.config.directory
        if root is not None:
            root = Path(root)
            root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.executor = executor or DeterministicExecutor()
        self.gateway = gateway or DictToolGateway({})
        self.memory = memory or ProjectMemoryStore(
            self.config.project,
            root=(root / "memory") if root else None,
            policy=self.config.retention,
        )
        self.run_context = RunContextStore((root / "context") if root else None)
        self.ledger = IdempotencyLedger((root / "ledger") if root else None)
        self.dags = TaskDAGStore((root / "dags") if root else None)
        self.skills = skills or SkillsLibrary((root / "skills") if root else None)
        if checkpoints is not None:
            self.checkpoint_store: CheckpointStore = checkpoints
        elif root is not None:
            self.checkpoint_store = FileCheckpointStore(
                root / "checkpoints", max_records=self.config.checkpoint_records
            )
        else:
            self.checkpoint_store = MemoryCheckpointStore()
        self.registry = registry
        self._clock = clock or _now
        self._runs: dict[str, WorkforceRun] = {}
        self._approvals: list[ApprovalRecord] = []
        self._cancelled: set[str] = set()
        self._evidence_extra: dict[str, EvidenceFact] = {}
        self._plan_inputs: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # planning
    # ------------------------------------------------------------------
    def roster(self) -> dict[str, Any]:
        grants: list[RoleGrant] = []
        if self.registry is not None:
            grants = resolve_grants(self.registry)
        return {
            "roles": roster_view(),
            "grants": [grant.model_dump() for grant in grants],
            "note": (
                "every role is read or staged-write unless it plans compute; none may approve"
            ),
        }

    def plan(
        self,
        objective: str,
        *,
        run_id: str | None = None,
        target_key: str | None = None,
        session_id: str | None = None,
        protein: str | None = None,
        dataset_id: str | None = None,
        workload: str | None = None,
        items: int = 10,
        include_ml: bool = True,
        include_hpc: bool = True,
        include_literature: bool = True,
        extra_roles: list[WorkforceRole] | None = None,
    ) -> SupervisorPlan:
        """Decompose the objective into validated delegations with declared schemas."""

        if not objective.strip():
            raise ValueError("an objective is required")
        run_id = run_id or f"wf-{uuid.uuid4().hex[:12]}"
        tasks: list[Delegation] = []
        skipped: list[str] = []
        rationale: list[str] = []

        if include_literature:
            tasks.append(
                delegation(
                    WorkforceRole.LITERATURE,
                    task_id="t1-literature",
                    question=f"What does the ingested literature say about: {objective}?",
                    purpose="establish which claims already have a cited source",
                    context_keys={"target": target_key or "", "task": "literature"},
                )
            )
            rationale.append("literature map first: every later claim needs a citation")
        else:
            skipped.append("literature_scientist: literature was disabled for this run")

        tasks.append(
            delegation(
                WorkforceRole.EVIDENCE,
                task_id="t2-evidence",
                question=(
                    "Which measurements support the objective, with what units and conditions?"
                ),
                purpose="check provenance, units and assay conditions before anything is claimed",
                depends_on=["t1-literature"] if include_literature else [],
                context_keys={"target": target_key or "", "task": "evidence"},
            )
        )
        rationale.append("curator runs on the literature output to check measurement provenance")

        if protein:
            tasks.append(
                delegation(
                    WorkforceRole.PROTEIN,
                    task_id="t3-protein",
                    question=(
                        f"What is known about protein {protein} (sequence, structures, assays)?"
                    ),
                    purpose="build a dossier so structural claims are grounded in records",
                    context_keys={"protein": protein, "accession": protein, "task": "protein"},
                )
            )
            rationale.append(f"protein dossier requested for {protein}")
        else:
            skipped.append("protein_scientist: no protein identifier was supplied")

        if dataset_id:
            tasks.append(
                delegation(
                    WorkforceRole.DATASET,
                    task_id="t4-dataset",
                    question=(
                        f"Is dataset {dataset_id} fit for the stated endpoint and leakage-free?"
                    ),
                    purpose="block training on a dataset that leaks or mis-maps endpoints",
                    context_keys={"endpoint": target_key or "", "task": "dataset"},
                )
            )
            rationale.append(f"dataset audit requested for {dataset_id}")
            if include_ml:
                tasks.append(
                    delegation(
                        WorkforceRole.ML,
                        task_id="t5-ml",
                        question=(
                            "Which approved experiment would test the objective, and on how "
                            "many seeds?"
                        ),
                        purpose="propose a bounded experiment with seeds and a baseline",
                        depends_on=["t4-dataset"],
                        context_keys={"target": target_key or "", "task": "ml"},
                    )
                )
                rationale.append("ML proposal follows the dataset audit, which may veto it")
            else:
                skipped.append("ml_scientist: ML was disabled for this run")
        else:
            skipped.append("dataset_scientist: no dataset version was supplied")
            skipped.append("ml_scientist: no dataset version was supplied")

        if workload and include_hpc:
            tasks.append(
                delegation(
                    WorkforceRole.HPC,
                    task_id="t6-hpc",
                    question=(
                        f"What would workload {workload!r} cost, and which jobs may be submitted?"
                    ),
                    purpose="plan the job DAG and submit only what a human approved",
                    context_keys={"target": target_key or "", "task": "hpc"},
                )
            )
            rationale.append(f"HPC plan requested for workload {workload!r}")
        elif not workload:
            skipped.append("hpc_scientist: no registered workload was named")

        for role in extra_roles or []:
            if role in {item.role for item in tasks} or role is WorkforceRole.SUPERVISOR:
                continue
            tasks.append(
                delegation(
                    role,
                    task_id=f"t{len(tasks) + 1}-{role.value}",
                    question=objective,
                    purpose="explicitly requested by the operator",
                )
            )

        report_tasks = [item.task_id for item in tasks]
        tasks.append(
            delegation(
                WorkforceRole.AUDITOR,
                task_id="t9-audit",
                question="Do these reports support their claims, and is anything unreproducible?",
                purpose="independent critique before the synthesis is published",
                depends_on=report_tasks,
                context_keys={"task": "audit"},
            )
        )
        rationale.append("the auditor runs last and can block the synthesis")

        if len(tasks) > self.config.max_tasks:
            optional = [
                item
                for item in tasks
                if item.role
                in {
                    WorkforceRole.PROTEIN,
                    WorkforceRole.DATASET,
                    WorkforceRole.ML,
                    WorkforceRole.HPC,
                }
            ]
            optional.sort(key=lambda item: list(WorkforceRole).index(item.role), reverse=True)
            while len(tasks) > self.config.max_tasks and optional:
                dropped = optional.pop(0)
                tasks = [item for item in tasks if item.task_id != dropped.task_id]
                skipped.append(f"{dropped.role.value}: dropped to stay inside the task budget")
            for item in tasks:
                item.depends_on = [
                    dep for dep in item.depends_on if dep in {t.task_id for t in tasks}
                ]

        plan = SupervisorPlan(
            run_id=run_id,
            objective=objective,
            target_key=target_key,
            session_id=session_id,
            delegations=tasks,
            skipped_roles=skipped,
            rationale=rationale,
            planner_version=stable_digest({"objective": objective})[:12],
        )
        if self.registry is not None:
            available = {spec.name for spec in self.registry.tools()}
            narrowed = 0
            for item in plan.delegations:
                kept = [name for name in item.allowed_tools if name in available]
                if len(kept) != len(item.allowed_tools):
                    narrowed += 1
                    plan.rationale.append(
                        f"{item.task_id}: {len(item.allowed_tools) - len(kept)} declared tool(s) "
                        "are not registered in this deployment and were not granted"
                    )
                item.allowed_tools = kept or list(item.allowed_tools)
            if narrowed:
                plan.rationale.append(
                    f"{narrowed} task(s) run with a narrower tool set than the roster declares"
                )
        validate_plan(plan)
        self._plan_inputs[run_id] = {
            "protein": protein,
            "dataset_id": dataset_id,
            "workload": workload,
            "items": items,
        }
        return plan

    # ------------------------------------------------------------------
    # run lifecycle
    # ------------------------------------------------------------------
    def run(
        self,
        objective: str,
        *,
        run_id: str | None = None,
        approval: str | None = None,
        **plan_kwargs: Any,
    ) -> WorkforceRun:
        """Plan and execute a fresh run. ``approval`` names the human approving execution."""

        plan = self.plan(objective, run_id=run_id, **plan_kwargs)
        existing = self._load_run(plan.run_id)
        if existing is not None and existing.state not in _TERMINAL:
            return self.resume(plan.run_id)
        if self.config.require_approval_for_run and not approval:
            record = WorkforceRun(
                run_id=plan.run_id,
                objective=objective,
                session_id=plan.session_id,
                target_key=plan.target_key,
                state=RunState.AWAITING_APPROVAL,
                plan=plan,
                nodes=self._nodes_from(plan),
                limitations=[
                    "execution requires a named human approval; call approve_run or pass approval"
                ],
            )
            self._save_run(record)
            self.dags.save(self._dag_from(record))
            return record
        record = self._new_run(plan, approval=approval)
        return self._execute(record)

    def approve_run(self, run_id: str, *, approver: str, note: str = "") -> WorkforceRun:
        record = self._require_run(run_id)
        if record.state is not RunState.AWAITING_APPROVAL:
            raise ValueError(f"{run_id} is {record.state.value}, not awaiting approval")
        if not approver.strip():
            raise ValueError("approval requires a named human approver")
        record.approvals.append(
            ApprovalRecord(
                kind="run", target=run_id, approved_by=approver, note=note, run_id=run_id
            ).model_dump()
        )
        record.state = RunState.PLANNING
        record.limitations = [
            item for item in record.limitations if "requires a named human" not in item
        ]
        self._save_run(record)
        return record

    def approve_job(
        self, run_id: str, *, workload: str, approver: str, note: str = ""
    ) -> ApprovalRecord:
        """Record a human approval for one workload submission in one run."""

        record = self._require_run(run_id)
        if not approver.strip():
            raise ValueError("approval requires a named human approver")
        if approver in {report.produced_by for report in record.reports}:
            raise ValueError("the worker that produced the plan may not approve its own submission")
        approval = ApprovalRecord(
            kind="hpc_submission",
            target=workload,
            approved_by=approver,
            note=note,
            run_id=run_id,
        )
        self._approvals.append(approval)
        record.approvals.append(approval.model_dump())
        self._reopen_role(record, WorkforceRole.HPC, reason=f"submission of {workload} approved")
        self._save_run(record)
        return approval

    def _reopen_role(self, record: WorkforceRun, role: WorkforceRole, *, reason: str) -> None:
        """Put a completed task back in the queue because an approval changed its inputs."""

        dag = self.dags.load(record.run_id) or self._dag_from(record)
        for node in dag.nodes.values():
            if node.role is not role or node.state is not TaskState.COMPLETED:
                continue
            node.state = TaskState.PENDING
            node.resumed_from = node.finished_at
            node.finished_at = None
            node.error = None
            node.skipped_reason = reason
            key = make_key(
                "task",
                role=node.role.value,
                task_id=node.task_id,
                inputs={"question": node.question},
            )
            self.ledger.reopen(key)
        self.dags.save(dag)
        self._sync_nodes(record, dag)
        if record.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_LIMITATIONS}:
            record.state = RunState.PAUSED
        record.operational_notes.append(
            f"{role.value} re-opened: {reason}; call resume to continue"
        )

    def approve_training(self, run_id: str, *, approver: str, note: str = "") -> ApprovalRecord:
        record = self._require_run(run_id)
        if not approver.strip():
            raise ValueError("approval requires a named human approver")
        if approver in {report.produced_by for report in record.reports}:
            raise ValueError("the worker that proposed the experiment may not approve its training")
        approval = ApprovalRecord(
            kind="ml_training", target="training", approved_by=approver, note=note, run_id=run_id
        )
        self._approvals.append(approval)
        record.approvals.append(approval.model_dump())
        # A proposal that was already produced without approval must actually run now, so
        # the ML task is re-opened exactly like an approved HPC submission.
        self._reopen_role(record, WorkforceRole.ML, reason="training approved")
        self._save_run(record)
        return approval

    def execute(self, run_id: str) -> WorkforceRun:
        """Execute or continue a run (idempotent: completed tasks are skipped)."""

        record = self._require_run(run_id)
        if record.state in _TERMINAL:
            return record
        if record.state is RunState.AWAITING_APPROVAL:
            raise CancelledRunError(f"{run_id} is awaiting human approval; call approve_run first")
        return self._execute(record)

    def resume(self, run_id: str) -> WorkforceRun:
        record = self._require_run(run_id)
        dag = self.dags.load(run_id) or self._dag_from(record)
        resumed = dag.resume()
        record.operational_notes = [
            item for item in record.operational_notes if not item.startswith("cancelled by")
        ]
        record.cancel_requested = False
        record.cancel_reason = None
        record.state = RunState.EXECUTING
        for node in dag.nodes.values():
            stored = record.node(node.task_id)
            if stored is not None:
                stored.state = node.state
        self._save_run(record)
        self.dags.save(dag)
        self._cancelled.discard(run_id)
        record.operational_notes.append(
            f"resumed at {_iso()}: {len(resumed)} unfinished task(s) re-opened, "
            f"{len(record.completed_tasks)} completed task(s) kept"
        )
        return self._execute(record)

    def cancel(self, run_id: str, *, reason: str = "", actor: str = "operator") -> WorkforceRun:
        record = self._require_run(run_id)
        if record.state in _TERMINAL:
            return record
        dag = self.dags.load(run_id) or self._dag_from(record)
        dag.cancel(reason=reason or f"cancelled by {actor}")
        record.cancel_requested = True
        record.cancel_reason = dag.cancel_reason
        record.state = RunState.CANCELLED
        for node in dag.nodes.values():
            stored = record.node(node.task_id)
            if stored is not None:
                stored.state = node.state
                stored.skipped_reason = node.skipped_reason
        record.operational_notes.append(f"cancelled by {actor}: {record.cancel_reason}")
        self._cancelled.add(run_id)
        self.dags.save(dag)
        self._save_run(record)
        self._checkpoint(record, dag, reason="cancelled")
        return record

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------
    def view(self, run_id: str) -> WorkforceRun:
        return self._require_run(run_id)

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for run_id, record in sorted(self._load_all().items()):
            out.append(
                {
                    "run_id": run_id,
                    "objective": record.objective,
                    "state": record.state.value,
                    "tasks": len(record.nodes),
                    "completed": len(record.completed_tasks),
                    "created_at": record.created_at,
                    "updated_at": record.updated_at,
                }
            )
        return out

    def reports(self, run_id: str) -> list[WorkerReport]:
        return list(self._require_run(run_id).reports)

    def synthesis(self, run_id: str) -> Synthesis | None:
        return self._require_run(run_id).synthesis

    def checkpoints(self, run_id: str) -> list[CheckpointRecord]:
        return self.checkpoint_store.history(run_id)

    def memory_search(
        self,
        *,
        keys: dict[str, str] | None = None,
        text: str | None = None,
        include_superseded: bool = True,
        statuses: set[MemoryStatus] | None = None,
    ) -> list[MemoryRecordView]:
        records = self.memory.search(
            keys or {}, text=text, include_superseded=include_superseded, statuses=statuses
        )
        return [record.view() for record in records]

    def memory_record(self, record_id: str) -> MemoryRecordView:
        return self.memory.get(record_id).view()

    def contradictions(self) -> list[dict[str, Any]]:
        return [group.model_dump() for group in self.memory.contradictions()]

    def approve_memory(
        self, record_id: str, *, approver: str, note: str = "", run_id: str | None = None
    ) -> MemoryRecordView:
        """Promote a proposed fact. The approver must be human and must not be the producer."""

        record = self.memory.approve(record_id, approver=approver, note=note)
        if run_id:
            stored = self._load_run(run_id)
            if stored is not None:
                stored.approvals.append(
                    ApprovalRecord(
                        kind="memory",
                        target=record_id,
                        approved_by=approver,
                        note=note,
                        run_id=run_id,
                    ).model_dump()
                )
                stored.memory_record_ids = sorted(set(stored.memory_record_ids) | {record_id})
                self._save_run(stored)
        return record.view()

    def propose_memory(self, record: MemoryRecord) -> MemoryRecordView:
        """Stage a fact an operator or service derived outside a worker task."""

        stored = self.memory.propose(
            record.statement,
            keys=record.keys,
            evidence_ids=record.evidence_ids,
            execution_ids=record.execution_ids,
            run_id=record.run_id,
            claim_class=record.claim_class,
            value=record.value,
            unit=record.unit,
            confidence=record.confidence,
            confidence_source=record.confidence_source,
            produced_by=record.produced_by,
            limitations=record.limitations,
            origin=record.origin,
            observed_at=record.observed_at,
        )
        return stored.view()

    def register_evidence(self, fact: EvidenceFact) -> EvidenceFact:
        """Teach the run what a given evidence id is (verified, stale, sourced where)."""

        self._evidence_extra[fact.evidence_id] = fact
        return fact

    # ------------------------------------------------------------------
    # execution internals
    # ------------------------------------------------------------------
    def _new_run(self, plan: SupervisorPlan, *, approval: str | None) -> WorkforceRun:
        record = WorkforceRun(
            run_id=plan.run_id,
            objective=plan.objective,
            session_id=plan.session_id,
            target_key=plan.target_key,
            state=RunState.PLANNING,
            plan=plan,
            nodes=self._nodes_from(plan),
        )
        if approval:
            record.approvals.append(
                ApprovalRecord(
                    kind="run", target=plan.run_id, approved_by=approval, run_id=plan.run_id
                ).model_dump()
            )
        self._save_run(record)
        self.dags.save(self._dag_from(record))
        self.run_context.start(plan.run_id, plan.objective)
        return record

    def _nodes_from(self, plan: SupervisorPlan) -> list[TaskNode]:
        return [
            TaskNode(
                task_id=item.task_id,
                role=item.role,
                question=item.question,
                output_schema=item.output_schema,
                depends_on=list(item.depends_on),
                produced_state=list(item.produces),
                idempotency_key=make_key(
                    "task",
                    role=item.role.value,
                    task_id=item.task_id,
                    inputs={"question": item.question},
                ),
            )
            for item in plan.delegations
        ]

    def _dag_from(self, record: WorkforceRun) -> TaskDAG:
        dag = TaskDAG(run_id=record.run_id, nodes={})
        for node in record.nodes:
            if node.task_id not in dag.nodes:
                dag.add(node.model_copy(deep=True))
        if record.cancel_requested:
            dag.cancelled = True
            dag.cancel_reason = record.cancel_reason
        return dag

    def _execute(self, record: WorkforceRun) -> WorkforceRun:
        plan = record.plan
        if plan is None:
            raise ValueError(f"{record.run_id} has no plan")
        dag = self.dags.load(record.run_id) or self._dag_from(record)
        delegation_plan = plan_parallel_groups(plan.delegations)
        record.state = RunState.EXECUTING
        record.limitations = [
            item for item in record.limitations if not item.startswith("execution requires")
        ]
        self._save_run(record)
        try:
            # Groups describe which tasks are *safe* to run together; this service executes
            # them sequentially in DAG order, so a crash leaves an unambiguous state. A
            # caller that parallelises must keep the group boundaries.
            for group in delegation_plan.groups:
                for task_id in group:
                    dag = self.dags.load(record.run_id) or dag
                    self._run_task(record, dag, plan, task_id)
        except CancelledRunError as exc:
            record.state = RunState.CANCELLED
            record.limitations.append(str(exc))
            # ``cancel`` may have been called from outside while a task was running; its DAG
            # is the newer one, so sync from the store rather than overwriting it.
            latest = self.dags.load(record.run_id) or dag
            self._sync_nodes(record, latest)
            self._save_run(record)
            self.dags.save(latest)
            return record

        dag = self.dags.load(record.run_id) or dag
        for task_id in list(dag.unfinished()):
            node = dag.nodes[task_id]
            if node.state is TaskState.PENDING:
                dag.mark_skipped(task_id, reason="a dependency did not complete")
                record.limitations.append(f"{task_id} was skipped: a dependency did not complete")
        self._sync_nodes(record, dag)
        self._stage_memory(record, dag)
        first = audit(
            record,
            memory=self.memory,
            evidence_index=self._evidence_index(),
        )
        record.critique = first
        self._synthesise(record, first)
        final = audit(
            record,
            memory=self.memory,
            evidence_index=self._evidence_index(),
            extra_findings=first.findings,
        )
        record.critique = _merge_critiques(first, final)
        record.state = (
            RunState.COMPLETED if record.critique.passed else RunState.COMPLETED_WITH_LIMITATIONS
        )
        if record.critique.blocking:
            record.limitations.append(
                "the critique blocked publication: " + "; ".join(record.critique.blocking[:5])
            )
        record.updated_at = _iso()
        self._sync_nodes(record, dag)
        self._save_run(record)
        self.dags.save(dag)
        self._checkpoint(record, dag, reason="completed")
        return record

    def _run_task(
        self, record: WorkforceRun, dag: TaskDAG, plan: SupervisorPlan, task_id: str
    ) -> None:
        if record.cancel_requested or record.run_id in self._cancelled:
            raise CancelledRunError(f"{record.run_id} was cancelled; {task_id} did not start")
        # Always read the DAG back: cancellation, a resume or a sibling task may have written
        # a newer state than the caller's copy.
        dag = self.dags.load(record.run_id) or dag
        node = dag.nodes.get(task_id)
        item = plan.delegation(task_id)
        if node is None or item is None:  # pragma: no cover - plan/DAG mismatch
            raise ValueError(f"{task_id} is not part of the plan")
        if node.state is TaskState.CANCELLED:
            return
        if node.state is TaskState.COMPLETED and record.report(task_id) is not None:
            return
        if not all(
            dag.nodes[dep].state is TaskState.COMPLETED
            for dep in item.depends_on
            if dep in dag.nodes
        ):
            node.state = TaskState.PENDING
            self.dags.save(dag)
            return

        if item.role is WorkforceRole.ML:
            dataset_report = record.report("t4-dataset")
            leakage = (
                (dataset_report.payload or {}).get("leakage_findings", []) if dataset_report else []
            )
            if leakage:
                dag.mark_skipped(
                    task_id,
                    reason=f"dataset leakage findings block training ({len(leakage)} finding(s))",
                )
                record.limitations.append(
                    f"{task_id} was skipped: the dataset audit reported leakage, so training it "
                    "would produce a number that cannot be trusted"
                )
                self._sync_nodes(record, dag)
                self._save_run(record)
                self.dags.save(dag)
                self._checkpoint(record, dag, reason=f"{task_id} skipped")
                return

        brief = self._brief(record, item)
        claim = self.ledger.claim(
            make_key(
                "task", role=item.role.value, task_id=task_id, inputs={"question": item.question}
            ),
            kind="task",
            payload={"question": item.question, "role": item.role.value},
            run_id=record.run_id,
            task_id=task_id,
        )
        existing_report = record.report(task_id)
        if claim.status == "completed" and existing_report is not None:
            dag.mark_completed(task_id, execution_ids=existing_report.tool_execution_ids)
            self.dags.save(dag)
            self._sync_nodes(record, dag)
            self._save_run(record)
            return

        dag.mark_running(task_id, resumed_from=node.resumed_from)
        self.dags.save(dag)
        self._sync_nodes(record, dag)
        self._save_run(record)

        submission_key: str | None = None
        if item.role is WorkforceRole.HPC:
            approval = self._approval_for(record.run_id, kind="hpc_submission")
            if approval is not None:
                submission_key = make_key(
                    "hpc_submit",
                    role=item.role.value,
                    task_id=task_id,
                    inputs={"workload": brief.inputs.get("workload"), "approval": approval},
                )
                submit_claim = self.ledger.claim(
                    submission_key,
                    kind="hpc_submit",
                    payload={"workload": brief.inputs.get("workload"), "approval": approval},
                    run_id=record.run_id,
                    task_id=task_id,
                )
                if submit_claim.duplicate:
                    brief.inputs["submission_disabled"] = True
            else:
                brief.inputs["approval"] = {}

        try:
            context = build_context(
                item.role,
                brief,
                memory=self.memory,
                run_context=self.run_context,
                available_evidence=self._known_evidence(),
            )
            gateway = BudgetedGateway(
                self.gateway,
                role=item.role,
                task_id=task_id,
                granted=list(item.allowed_tools),
                budget=context.tool_budget,
            )
            report = self.executor.execute(brief, context, gateway)
        except Exception as exc:  # noqa: BLE001 - a worker failure must not abort the run
            dag = self.dags.load(record.run_id) or dag
            node = dag.nodes[task_id]
            node.error = f"{type(exc).__name__}: {exc}"[:500]
            dag.mark_failed(task_id, error=node.error)
            self.ledger.release(claim.key)
            self.dags.save(dag)
            record.limitations.append(f"{task_id} failed: {node.error}")
            self._sync_nodes(record, dag)
            self._save_run(record)
            self._checkpoint(record, dag, reason=f"{task_id} failed")
            return

        # Reload: a cancellation or a resumed sibling may have changed the DAG while this
        # task was executing, and saving a stale copy would erase that record.
        dag = self.dags.load(record.run_id) or dag
        node = dag.nodes[task_id]
        record.reports = [item for item in record.reports if item.task_id != task_id] + [report]
        record.execution_ids = sorted(set(record.execution_ids) | set(report.tool_execution_ids))
        record.evidence_ids = sorted(set(record.evidence_ids) | set(report.evidence_ids))
        dag.mark_completed(task_id, execution_ids=report.tool_execution_ids)
        self.ledger.complete(claim.key, result_ref=f"report:{task_id}")
        if submission_key is not None and (report.payload or {}).get("submitted_jobs"):
            self.ledger.complete(submission_key, result_ref=f"jobs:{task_id}")
        self.run_context.append(
            record.run_id,
            TranscriptEntry(
                kind=f"{item.role.value}",
                actor=report.produced_by,
                text=report.answer[:400],
                evidence_ids=report.evidence_ids,
                execution_ids=report.tool_execution_ids,
                caveats=report.limitations,
                pinned=bool(report.limitations),
            ),
        )
        self.run_context.set_task_state(
            record.run_id,
            task_id,
            {
                "status": report.status.value,
                "evidence_ids": report.evidence_ids,
                "confidence": report.confidence,
            },
        )
        record.updated_at = _iso()
        self._sync_nodes(record, dag)
        self._save_run(record)
        self.dags.save(dag)
        self._checkpoint(record, dag, reason=f"{task_id} completed")

    def _brief(self, record: WorkforceRun, item: Delegation) -> WorkerBrief:
        spec: RoleSpec = get_role(item.role)
        inputs: dict[str, Any] = {}
        extras = self._plan_inputs.get(record.run_id, {})
        if item.role is WorkforceRole.LITERATURE:
            inputs["query"] = record.objective
        elif item.role is WorkforceRole.EVIDENCE:
            literature = record.report("t1-literature")
            inputs["required_evidence"] = literature.evidence_ids if literature else []
        elif item.role is WorkforceRole.PROTEIN:
            inputs["protein"] = extras.get("protein") or record.target_key
        elif item.role is WorkforceRole.DATASET:
            inputs["dataset_id"] = extras.get("dataset_id")
        elif item.role is WorkforceRole.ML:
            inputs["dataset_id"] = extras.get("dataset_id")
            inputs["approved"] = self._approval_for(record.run_id, kind="ml_training") is not None
            inputs["run_training"] = bool(inputs["approved"])
        elif item.role is WorkforceRole.HPC:
            inputs["workload"] = extras.get("workload")
            inputs["items"] = int(extras.get("items", 10))
            approval = self._approval_for(record.run_id, kind="hpc_submission")
            inputs["approval"] = (
                {"approved_by": approval["approved_by"], "job": extras.get("workload")}
                if approval
                else {}
            )
        elif item.role is WorkforceRole.AUDITOR:
            inputs["prior_reports"] = [
                report.model_dump(mode="json")
                for report in record.reports
                if report.role is not WorkforceRole.AUDITOR
            ]
        return WorkerBrief(
            task_id=item.task_id,
            role=item.role,
            objective=record.objective,
            question=item.question,
            output_schema=item.output_schema,
            allowed_tools=list(item.allowed_tools),
            context_keys=dict(item.context_keys),
            inputs=inputs,
            depends_on=list(item.depends_on),
            max_tool_calls=min(item.max_tool_calls, spec.max_tool_calls),
            context_budget_bytes=min(
                spec.context_budget_bytes, self.config.context_budget_bytes * 2
            ),
            idempotency_key=make_key(
                "task", role=item.role.value, task_id=item.task_id, inputs={"q": item.question}
            ),
            produces=list(item.produces),
        )

    def _approval_for(self, run_id: str, *, kind: str) -> dict[str, Any] | None:
        for approval in reversed(self._approvals):
            if approval.run_id == run_id and approval.kind == kind:
                return approval.model_dump()
        stored = self._load_run(run_id)
        if stored is not None:
            for raw in reversed(stored.approvals):
                if raw.get("kind") == kind:
                    return raw
        return None

    # ------------------------------------------------------------------
    # memory staging
    # ------------------------------------------------------------------
    def _stage_memory(self, record: WorkforceRun, dag: TaskDAG) -> None:
        staged: set[str] = set(record.memory_record_ids)
        for report in record.reports:
            spec = get_role(report.role)
            if not spec.proposes_memory:
                continue
            key = make_key(
                "memory_stage",
                role=report.role.value,
                task_id=report.task_id,
                inputs={"run": record.run_id},
            )
            claim = self.ledger.claim(
                key,
                kind="memory_stage",
                payload={"run": record.run_id, "task": report.task_id},
                run_id=record.run_id,
                task_id=report.task_id,
            )
            if claim.duplicate:
                continue
            produced = self._memory_proposals(record, report)
            for proposal in produced:
                # Proposals are always PROPOSED; approving is a human act.
                if proposal.status is MemoryStatus.PROPOSED:
                    staged.add(proposal.record_id)
            if produced:
                self.ledger.complete(
                    key, result_ref="memory:" + ",".join(item.record_id for item in produced)
                )
        record.memory_record_ids = sorted(staged)

    def _memory_proposals(self, record: WorkforceRun, report: WorkerReport) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        payload = report.payload or {}
        keys_base = {
            key: value
            for key, value in {
                "target": record.target_key,
                "protein": self._plan_inputs.get(record.run_id, {}).get("protein"),
                "task": report.task_id,
            }.items()
            if value
        }
        if report.role is WorkforceRole.EVIDENCE:
            for measurement in payload.get("measurements", []) or []:
                evidence_ids = [str(item) for item in measurement.get("evidence_ids", []) or []]
                if not evidence_ids:
                    continue
                keys = dict(keys_base)
                keys["fact_key"] = str(measurement.get("fact_key") or "measurement")
                out.append(
                    self.memory.propose(
                        statement=str(measurement.get("statement") or "")[:1000],
                        keys=keys,
                        evidence_ids=evidence_ids,
                        execution_ids=report.tool_execution_ids,
                        run_id=record.run_id,
                        claim_class=(
                            "experimental_measurement"
                            if measurement.get("verified")
                            else "literature_assertion"
                        ),
                        value=measurement.get("value"),
                        unit=measurement.get("unit"),
                        confidence=report.confidence,
                        confidence_source="deterministic",
                        produced_by=report.produced_by,
                        limitations=list(report.limitations),
                        observed_at=report.created_at,
                    )
                )
        elif report.role is WorkforceRole.ML:
            seeds = list(payload.get("seeds", []) or [])
            metrics = dict(payload.get("metrics", {}) or {})
            if metrics and len(seeds) >= 2:
                out.append(
                    self.memory.propose(
                        statement=(
                            f"{report.task_id} measured {sorted(metrics)} on {len(seeds)} seeds"
                        ),
                        keys={**keys_base, "fact_key": "ml_result"},
                        evidence_ids=[],
                        execution_ids=report.tool_execution_ids,
                        run_id=record.run_id,
                        claim_class="deterministic_computation",
                        confidence=report.confidence,
                        confidence_source="deterministic",
                        produced_by=report.produced_by,
                        limitations=list(report.limitations),
                        observed_at=report.created_at,
                    )
                )
        elif report.role is WorkforceRole.PROTEIN:
            if report.evidence_ids and payload.get("structure_count"):
                out.append(
                    self.memory.propose(
                        statement=(
                            f"{payload.get('protein_id')} has {payload['structure_count']} "
                            "structures on record"
                        ),
                        keys={**keys_base, "fact_key": "structure_count"},
                        evidence_ids=report.evidence_ids,
                        execution_ids=report.tool_execution_ids,
                        run_id=record.run_id,
                        claim_class="database_annotation",
                        confidence=report.confidence,
                        confidence_source="deterministic",
                        produced_by=report.produced_by,
                        limitations=list(report.limitations),
                        observed_at=report.created_at,
                    )
                )
        elif report.role is WorkforceRole.DATASET and payload.get("leakage_findings"):
            out.append(
                self.memory.propose(
                    statement=(
                        f"dataset {payload.get('dataset_id')} has leakage findings: "
                        + "; ".join(str(item) for item in payload["leakage_findings"])[:400]
                    ),
                    keys={**keys_base, "fact_key": "dataset_leakage"},
                    evidence_ids=[],
                    execution_ids=report.tool_execution_ids,
                    run_id=record.run_id,
                    claim_class="curated_record",
                    confidence=report.confidence,
                    confidence_source="deterministic",
                    produced_by=report.produced_by,
                    limitations=list(report.limitations),
                    observed_at=report.created_at,
                )
            )
        return out

    # ------------------------------------------------------------------
    # synthesis
    # ------------------------------------------------------------------
    def _synthesise(self, record: WorkforceRun, critique: Any) -> None:
        blocked_tasks = {item.split(":", 1)[1] for item in critique.blocking if ":" in item}
        claims: list[SynthesisClaim] = []
        not_done: list[str] = []
        limitations: list[str] = []
        for report in record.reports:
            if report.role is WorkforceRole.AUDITOR:
                continue
            if report.task_id in blocked_tasks:
                not_done.append(
                    f"{report.task_id} excluded from the synthesis: a blocking critique finding"
                )
                limitations.extend(report.limitations)
                continue
            if report.status in {ReportStatus.UNAVAILABLE, ReportStatus.FAILED}:
                not_done.append(f"{report.task_id}: {report.status.value}")
                limitations.extend(report.limitations)
                continue
            limitations.extend(report.limitations)
            payload = report.payload or {}
            if report.role is WorkforceRole.EVIDENCE:
                for measurement in payload.get("measurements", []) or []:
                    evidence_ids = [str(item) for item in measurement.get("evidence_ids", []) or []]
                    claims.append(
                        SynthesisClaim(
                            statement=str(measurement.get("statement") or "")[:1500],
                            evidence_ids=evidence_ids,
                            claim_class=(
                                "experimental_measurement"
                                if measurement.get("verified")
                                else "literature_assertion"
                            ),
                            confidence=report.confidence if measurement.get("verified") else 0.35,
                            support=[report.task_id],
                        )
                    )
            elif report.role is WorkforceRole.LITERATURE:
                for claim in payload.get("claims", []) or []:
                    citations = [
                        item
                        for item in report.citations
                        if any(
                            citation.get("evidence_id") == item.evidence_id
                            for citation in claim.get("citations", [])
                            if isinstance(citation, dict)
                        )
                    ]
                    claims.append(
                        SynthesisClaim(
                            statement=str(claim.get("statement") or "")[:1500],
                            evidence_ids=[
                                item.evidence_id for item in citations if item.evidence_id
                            ],
                            citations=citations,
                            claim_class="literature_assertion",
                            confidence=0.4,
                            support=[report.task_id],
                        )
                    )
            elif report.role is WorkforceRole.PROTEIN:
                if payload.get("structure_count"):
                    claims.append(
                        SynthesisClaim(
                            statement=(
                                f"{payload.get('protein_id')} has {payload['structure_count']} "
                                "structure records"
                            ),
                            evidence_ids=report.evidence_ids,
                            claim_class="database_annotation",
                            confidence=report.confidence,
                            support=[report.task_id],
                        )
                    )
            elif report.role is WorkforceRole.DATASET:
                claims.append(
                    SynthesisClaim(
                        statement=(
                            f"dataset {payload.get('dataset_id')} is "
                            f"{payload.get('eligibility_verdict')} for the stated endpoint"
                        ),
                        evidence_ids=report.evidence_ids,
                        claim_class="curated_record",
                        confidence=report.confidence,
                        support=[report.task_id],
                    )
                )
            elif report.role is WorkforceRole.ML:
                metrics = dict(payload.get("metrics") or {})
                seeds = list(payload.get("seeds") or [])
                if metrics and len(seeds) >= 2:
                    claims.append(
                        SynthesisClaim(
                            statement=(
                                f"on {len(seeds)} seeds, {sorted(metrics)} were measured "
                                f"({report.task_id})"
                            ),
                            evidence_ids=report.evidence_ids,
                            claim_class="deterministic_computation",
                            confidence=report.confidence,
                            support=[report.task_id],
                        )
                    )
                elif metrics:
                    not_done.append(
                        f"{report.task_id}: single-seed metrics are not published as a result"
                    )
                else:
                    not_done.append(
                        f"{report.task_id}: no metrics ({payload.get('approval_state')})"
                    )
            elif report.role is WorkforceRole.HPC:
                for estimate in payload.get("estimates", []) or []:
                    claims.append(
                        SynthesisClaim(
                            statement=(
                                f"{estimate.get('workload')} is estimated at "
                                f"{estimate.get('walltime_minutes')} min walltime for "
                                f"{estimate.get('items')} items (an estimate, not a measurement)"
                            ),
                            evidence_ids=report.evidence_ids,
                            claim_class="model_prediction",
                            confidence=0.3,
                            support=[report.task_id],
                            execution_ids=list(report.tool_execution_ids),
                        )
                    )

        disagreements, resolutions = resolve_run(
            record,
            evidence_index=self._evidence_index(),
            memory=self.memory,
        )
        contradictions = [group.fact_key for group in self.memory.contradictions()]
        contradictions.extend(
            resolution.fact_key
            for resolution in resolutions
            if resolution.verdict.value != "resolved"
        )
        for resolution in resolutions:
            if resolution.verdict.value != "resolved":
                for claim in claims:
                    if resolution.fact_key and resolution.fact_key in claim.statement:
                        claim.contested_by.append(
                            f"{resolution.fact_key} is {resolution.verdict.value}"
                        )
            else:
                for claim in claims:
                    if resolution.fact_key and resolution.fact_key in claim.statement:
                        claim.contested_by.append(resolution.winner_task or "unresolved")

        open_questions = [
            resolution.fact_key
            for resolution in resolutions
            if resolution.verdict.value != "resolved"
        ]
        open_questions.extend(record.plan.skipped_roles if record.plan else [])

        confidence = 0.0
        if claims:
            confidence = round(sum(claim.confidence for claim in claims) / len(claims), 3)
        evidence_ids = sorted({item for claim in claims for item in claim.evidence_ids})
        synthesis = Synthesis(
            run_id=record.run_id,
            objective=record.objective,
            claims=claims,
            contradictions=sorted(set(contradictions)),
            resolutions=resolutions,
            open_questions=sorted(set(open_questions)),
            recommended_actions=self._next_actions(record, resolutions),
            not_done=sorted(set(not_done)),
            critique=critique,
            evidence_ids=evidence_ids,
            execution_ids=record.execution_ids,
            confidence=confidence,
            confidence_basis=(
                f"mean of {len(claims)} claim confidences" if claims else "no claims"
            ),
            limitations=sorted(set(limitations))[:25],
            memory_record_ids=sorted(record.memory_record_ids),
        )
        record.synthesis = synthesis
        record.updated_at = _iso()
        self._save_run(record)
        _ = disagreements

    def _next_actions(self, record: WorkforceRun, resolutions: list[Resolution]) -> list[str]:
        actions: list[str] = []
        for resolution in resolutions:
            if resolution.verdict.value == "needs_evidence":
                actions.append(f"obtain a measurement for {resolution.fact_key}")
            elif resolution.verdict.value == "unresolved":
                actions.append(f"a human must arbitrate {resolution.fact_key}")
        for report in record.reports:
            if report.recommended_next_action:
                actions.append(report.recommended_next_action)
        return sorted(set(actions))[:10]

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _known_evidence(self) -> set[str]:
        known: set[str] = set()
        for record in self.memory.all():
            known.update(record.evidence_ids)
        known.update(self._evidence_extra)
        for run in self._load_all().values():
            known.update(run.evidence_ids)
        return known

    def _evidence_index(self) -> dict[str, EvidenceFact]:
        index = dict(self._evidence_extra)
        for record in self.memory.all():
            for evidence_id in record.evidence_ids:
                fact = index.setdefault(evidence_id, EvidenceFact(evidence_id=evidence_id))
                if record.status is MemoryStatus.REVIEWED and record.confidence >= 0.5:
                    fact.verified = True
                if record.status is MemoryStatus.SUPERSEDED:
                    fact.superseded = True
                if fact.claim_class == "unknown":
                    fact.claim_class = record.claim_class
                fact.observed_at = fact.observed_at or record.observed_at
        return index

    def _checkpoint(self, record: WorkforceRun, dag: TaskDAG, *, reason: str) -> None:
        sequence = record.checkpoint_sequence + 1
        checkpoint = CheckpointRecord(
            run_id=record.run_id,
            sequence=sequence,
            engine=HarnessEngine.DETERMINISTIC,
            state=HarnessRunState.EXECUTING
            if record.state not in _TERMINAL
            else HarnessRunState.COMPLETED,
            step_index=len(dag.completed()),
            completed_steps=dag.completed(),
            budget_usage=BudgetUsage(
                steps=len(dag.completed()),
                tool_calls=len(record.execution_ids),
                seconds=0.0,
            ),
            payload_checksum=stable_digest(record.model_dump(mode="json")),
            created_at=self._clock(),
            engine_state={
                "reason": reason,
                "run_state": record.state.value,
                "dag": dag.model_dump(mode="json"),
                "nodes": [node.model_dump(mode="json") for node in record.nodes],
            },
        )
        self.checkpoint_store.save(checkpoint)
        record.checkpoint_sequence = sequence
        self._save_run(record)

    def _sync_nodes(self, record: WorkforceRun, dag: TaskDAG) -> None:
        """Mirror live DAG transitions onto the persisted run view."""

        for node in record.nodes:
            live = dag.nodes.get(node.task_id)
            if live is None:
                continue
            node.state = live.state
            node.attempts = live.attempts
            node.execution_ids = list(live.execution_ids)
            node.report_task_id = live.report_task_id
            node.error = live.error
            node.started_at = live.started_at
            node.finished_at = live.finished_at
            node.resumed_from = live.resumed_from
            node.skipped_reason = live.skipped_reason

    def _save_run(self, record: WorkforceRun) -> None:
        record.updated_at = _iso()
        for node in record.nodes:
            record.node(node.task_id)
        self._runs[record.run_id] = record
        if self.root is not None:
            doc = _run_document(self.root, record.run_id)
            doc.write(record.model_dump(mode="json"))

    def _load_run(self, run_id: str) -> WorkforceRun | None:
        if run_id in self._runs:
            return self._runs[run_id]
        if self.root is None:
            return None
        doc = _run_document(self.root, run_id)
        if not doc.path.exists():
            return None
        raw = doc.read() or {}
        if not raw:
            return None
        record = WorkforceRun.model_validate(raw)
        self._runs[run_id] = record
        return record

    def _require_run(self, run_id: str) -> WorkforceRun:
        record = self._load_run(run_id)
        if record is None:
            raise RunNotFoundError(f"no workforce run {run_id!r}")
        return record

    def _load_all(self) -> dict[str, WorkforceRun]:
        if self.root is None:
            return dict(self._runs)
        directory = self.root / "runs"
        if not directory.exists():
            return dict(self._runs)
        for path in sorted(directory.glob("*.json")):
            run_id = path.stem.removeprefix("run-")
            self._load_run(run_id)
        return dict(self._runs)


def _run_document(root: Path, run_id: str) -> Any:
    from enzyme_x.workforce.storage import JsonDocument

    return JsonDocument(root / "runs" / f"run-{run_id}.json", default={})


def _merge_critiques(first: Any, final: Any) -> Any:
    seen: set[tuple[str, str]] = set()
    findings = []
    for finding in [*first.findings, *final.findings]:
        key = (finding.code, finding.subject)
        if key in seen:
            continue
        seen.add(key)
        findings.append(finding)
    blocking = sorted({*first.blocking, *final.blocking})
    verdict = "blocked" if blocking else ("pass_with_findings" if findings else "pass")
    return first.model_copy(update={"findings": findings, "blocking": blocking, "verdict": verdict})


__all__ = [
    "ApprovalRecord",
    "WorkforceConfig",
    "WorkforceService",
]
