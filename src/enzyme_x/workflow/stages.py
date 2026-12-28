"""The sixteen stages of one autonomous research iteration.

Each stage is a function of a :class:`StageContext` returning a JSON-safe dict with a
``status`` (a :class:`StageStatus`) plus its payload. The runner persists the payload in
EGIR's ``step_status`` under the stage name, so a resumed session skips what already ran —
the same mechanism the Phase 4 orchestrator uses.

Stages compose existing pieces rather than reimplementing them:

* gaps, questions, searches, claim staging and verification come from
  :mod:`enzyme_x.research` (deterministic, record-backed);
* the specialist work (protein dossier, dataset audit, ML proposal, HPC plan, critique)
  comes from :mod:`enzyme_x.workforce` through the MCP-backed tool gateway;
* scoring comes from :func:`enzyme_x.research.scoring.scorecard`;
* approvals are recorded as EGIR ``research_decisions``.

A stage never fabricates a result. When something is unavailable it says so with a
:class:`FailedOperation`, and the synthesis reports it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import (
    CandidateClaimStatus,
)
from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.database.models import Publication
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import (
    ResearchIteration,
    ResearchSearch,
    ResearchSession,
)
from enzyme_x.research import gaps as gap_mod
from enzyme_x.research import hypotheses as hypothesis_mod
from enzyme_x.research import planning as planning_mod
from enzyme_x.research import scoring
from enzyme_x.research.claims import persist_candidates
from enzyme_x.research.governance import record_decision
from enzyme_x.research.retrieval import ingest_new_publications, rank_publications
from enzyme_x.research.verification import verify_and_audit
from enzyme_x.research_agents.agents import candidates_from_publication
from enzyme_x.workflow.catalog import WorkflowDefinition
from enzyme_x.workflow.contracts import (
    ApprovalRequest,
    ArtifactRef,
    DiscoveryReport,
    EvidenceAudit,
    ExperimentDesign,
    FailedOperation,
    FalsifiableQuestion,
    QuantitativeResult,
    Scope,
    StopCriteria,
    SuccessCriterion,
    VerificationReport,
)
from enzyme_x.workflow.dossier import (
    build_dossier,
    collect_evidence,
    computational_outputs,
    dossier_files,
    export_dossier,
    load_dossier,
)
from enzyme_x.workflow.progress import (
    classify_progress,
    duplicate_queries,
    unanswered_questions,
)
from enzyme_x.workflow.semantics import (
    ApprovalKind,
    OperationState,
    ProtectedConstraintError,
    ScopeError,
    StageStatus,
    StopReason,
    WorkflowStage,
    WorkflowType,
)
from enzyme_x.workforce.contracts import WorkerReport, WorkforceRun
from enzyme_x.workforce.execution import ToolCallResult
from enzyme_x.workforce.semantics import ReportStatus
from enzyme_x.workforce.service import WorkforceService

WORKFLOW_TASK_ROLE: dict[str, str] = {
    WorkflowStage.SCOPE.value: "supervisor",
    WorkflowStage.EVIDENCE_AUDIT.value: "supervisor",
    WorkflowStage.GAP_IDENTIFICATION.value: "supervisor",
    WorkflowStage.DISCOVERY.value: "researcher",
    WorkflowStage.VERIFICATION.value: "auditor",
    WorkflowStage.PROTEIN_DOSSIER.value: "protein_scientist",
    WorkflowStage.DATASET_MODEL_AUDIT.value: "dataset_scientist",
    WorkflowStage.HYPOTHESES.value: "supervisor",
    WorkflowStage.EXPERIMENT_DESIGN.value: "ml_scientist",
    WorkflowStage.APPROVAL.value: "governance",
    WorkflowStage.EXECUTION.value: "hpc_scientist",
    WorkflowStage.VALIDATION.value: "auditor",
    WorkflowStage.CRITIQUE.value: "critic",
    WorkflowStage.SYNTHESIS.value: "synthesizer",
    WorkflowStage.SCORECARD.value: "supervisor",
    WorkflowStage.ITERATION_DECISION.value: "supervisor",
}


def _now() -> datetime:
    return datetime.now(UTC)


def _ok(summary: str, **payload: Any) -> dict[str, Any]:
    return {"status": StageStatus.COMPLETED.value, "summary": summary, **payload}


def _skipped(summary: str, reason: str, **payload: Any) -> dict[str, Any]:
    return {
        "status": StageStatus.SKIPPED.value,
        "summary": summary,
        "blocked_reason": reason,
        **payload,
    }


def _blocked(summary: str, reason: str, **payload: Any) -> dict[str, Any]:
    return {
        "status": StageStatus.BLOCKED.value,
        "summary": summary,
        "blocked_reason": reason,
        **payload,
    }


def _status_of(result: Mapping[str, Any] | None) -> str:
    if not result:
        return StageStatus.PENDING.value
    return str(result.get("status") or StageStatus.PENDING.value)


@dataclass
class StageContext:
    """Everything a stage may touch, and nothing more."""

    db: Session
    settings: Any
    session_row: ResearchSession
    iteration: ResearchIteration
    definition: WorkflowDefinition
    repo: ResearchRepository
    searcher: Any
    workforce: WorkforceService
    gateway: Any
    inputs: dict[str, Any] = field(default_factory=dict)
    approver: str | None = None
    approvals: dict[str, str] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    task: Any = None
    event: Callable[..., None] | None = None
    charge: Callable[..., Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    # -- helpers ---------------------------------------------------------
    @property
    def session_id(self) -> str:
        return self.session_row.id

    @property
    def iteration_number(self) -> int:
        return int(self.iteration.number)

    def open_gaps(self, *, limit: int = 100) -> list[Any]:
        return [
            gap
            for gap in self.repo.gaps_for(self.session_id, limit=limit)
            if gap.status not in {"resolved", "archived"}
        ]

    def previous(self, stage: WorkflowStage | str) -> dict[str, Any]:
        key = stage.value if isinstance(stage, WorkflowStage) else str(stage)
        result = self.outputs.get(key) or {}
        return result.get("result") or result

    def set_state(self, **values: Any) -> None:
        self.state.update(values)

    def run_task(self, task_type: str, title: str, payload: dict[str, Any] | None = None) -> Any:
        if self.task is None:
            return None
        role = WORKFLOW_TASK_ROLE.get(task_type, "supervisor")
        return self.task(role, task_type, title, payload or {})

    def finish_task(self, task: Any, result: dict[str, Any]) -> None:
        if task is None or self.task is None:
            return
        finisher = getattr(self.task, "finish", None)
        if finisher is not None:
            finisher(task, result)

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event is not None:
            self.event(event_type, payload)

    def charge_budget(self, **delta: float) -> None:
        if self.charge is not None:
            self.charge(**delta)

    def workforce_record(self) -> WorkforceRun | None:
        run_id = self.state.get("workforce_run_id")
        if not run_id:
            return None
        try:
            return self.workforce.view(str(run_id))
        except Exception:  # noqa: BLE001 - a missing run is reported by the stages
            return None

    def report(self, task_id: str) -> WorkerReport | None:
        record = self.workforce_record()
        return record.report(task_id) if record is not None else None


# ---------------------------------------------------------------------------
# 1. scope
# ---------------------------------------------------------------------------


def _question(spec: tuple[str, str], definition: WorkflowDefinition) -> FalsifiableQuestion:
    question, falsified_if = spec
    addressed: WorkflowStage | None = None
    if definition.include_ml and WorkflowStage.EXECUTION in definition.stages:
        addressed = WorkflowStage.VALIDATION
    elif WorkflowStage.VERIFICATION in definition.stages:
        addressed = WorkflowStage.VERIFICATION
    elif WorkflowStage.DATASET_MODEL_AUDIT in definition.stages:
        addressed = WorkflowStage.DATASET_MODEL_AUDIT
    return FalsifiableQuestion(question=question, falsified_if=falsified_if, addressed_by=addressed)


def build_scope(
    *,
    objective: str,
    definition: WorkflowDefinition,
    iteration: int,
    inputs: Mapping[str, Any],
    stop_criteria: StopCriteria,
) -> Scope:
    """Turn an objective into a bounded, falsifiable scope — or refuse."""

    if not objective.strip():
        raise ScopeError("an objective is required")
    missing = [name for name in definition.requires if not str(inputs.get(name) or "").strip()]
    if missing:
        raise ScopeError(
            f"workflow {definition.key.value} requires {missing}; supply them before starting"
        )
    questions = [_question(spec, definition) for spec in definition.questions]
    if not questions:
        questions = [
            FalsifiableQuestion(
                question=f"Does the recorded evidence answer: {objective}?",
                falsified_if="No verified claim and no stored measurement addresses the objective.",
                addressed_by=WorkflowStage.VERIFICATION
                if WorkflowStage.VERIFICATION in definition.stages
                else WorkflowStage.EVIDENCE_AUDIT,
            )
        ]
    criteria = [
        SuccessCriterion(
            key=f"criterion-{index}",
            statement=statement,
            measurable_by="the dossier section that reports it",
        )
        for index, statement in enumerate(definition.success_criteria, start=1)
    ]
    in_scope = [
        f"objective: {objective}",
        f"workflow: {definition.title}",
        "specialist delegation through the Milestone 9 workforce",
    ]
    for name in ("protein", "dataset", "target", "workload"):
        value = str(inputs.get(name) or "").strip()
        if value:
            in_scope.append(f"{name}: {value}")
    return Scope(
        objective=objective,
        workflow=definition.key,
        iteration=iteration,
        in_scope=in_scope,
        out_of_scope=list(definition.out_of_scope),
        success_criteria=criteria,
        falsifiable_questions=questions,
        stop_criteria=stop_criteria,
        required_inputs={name: str(inputs.get(name) or "") for name in definition.requires},
    )


def scope_stage(ctx: StageContext) -> dict[str, Any]:
    scope = ctx.state.get("scope")
    if not scope:
        raise ScopeError("the workflow has no scope; the runner must build one first")
    parsed = Scope.model_validate(scope)
    task = ctx.run_task("scope", f"Scope {parsed.workflow.value}")
    ctx.finish_task(task, {"questions": len(parsed.falsifiable_questions)})
    return _ok(
        f"{len(parsed.falsifiable_questions)} falsifiable question(s), "
        f"{len(parsed.success_criteria)} success criterion/criteria",
        scope=parsed.model_dump(mode="json"),
    )


# ---------------------------------------------------------------------------
# 2. baseline evidence audit
# ---------------------------------------------------------------------------


def evidence_audit_stage(ctx: StageContext) -> dict[str, Any]:
    indicators = scoring.all_indicators(ctx.db, ctx.session_id)
    claims = ctx.repo.claims_for(ctx.session_id, limit=1000)
    publications = ctx.db.query(Publication).count()
    classes: dict[str, int] = {}
    for claim in claims:
        classes[str(claim.evidence_type or "unknown")] = (
            classes.get(str(claim.evidence_type or "unknown"), 0) + 1
        )
    datasets = {
        str(key): dict(value or {}) for key, value in (indicators.get("datasets") or {}).items()
    }
    models = {
        str(key): dict(value or {}) for key, value in (indicators.get("predictive") or {}).items()
    }
    unavailable: list[str] = []
    if publications == 0:
        unavailable.append("no publication has been ingested yet")
    verified = int((indicators.get("evidence") or {}).get("verified_claims") or 0)
    if verified == 0:
        unavailable.append("no claim is verified; every finding will be a candidate only")
    if not any(item.get("status") == "ready" for item in datasets.values()):
        unavailable.append("no dataset version is ready for modelling")
    if not models:
        unavailable.append("no trained model is registered for any target")
    audit = EvidenceAudit(
        publications=publications,
        verified_claims=verified,
        candidate_claims=len(claims),
        contradictory_claims=len(
            [c for c in claims if c.status == CandidateClaimStatus.CONTRADICTORY.value]
        ),
        pending_review=len([c for c in claims if c.review_status == "pending"]),
        applied_experiments=len([c for c in claims if c.applied_experiment_id]),
        open_gaps=len(ctx.open_gaps()),
        datasets=datasets,
        models=models,
        evidence_classes=classes,
        unavailable=unavailable,
        note="baseline audit: what the project already knows before this iteration",
    )
    task = ctx.run_task("evidence_audit", "Baseline evidence audit")
    ctx.finish_task(task, {"verified_claims": verified, "publications": publications})
    ctx.emit("workflow_evidence_audited", audit.model_dump(mode="json"))
    return _ok(
        f"{verified} verified claim(s) over {publications} publication(s)",
        audit=audit.model_dump(mode="json"),
    )


# ---------------------------------------------------------------------------
# 3. gaps
# ---------------------------------------------------------------------------


def gap_stage(ctx: StageContext) -> dict[str, Any]:
    detected = gap_mod.detect_gaps(ctx.db)
    persisted = gap_mod.persist_gaps(
        ctx.db, ctx.session_id, detected, iteration_number=ctx.iteration_number
    )
    _ = ctx.session_row
    ctx.emit("workflow_gaps_detected", dict(persisted))
    task = ctx.run_task("gap_identification", "Detect knowledge gaps")
    ctx.finish_task(task, dict(persisted))
    return _ok(f"{persisted.get('created', 0)} new gap(s)", gaps=dict(persisted))


# ---------------------------------------------------------------------------
# 4. discovery
# ---------------------------------------------------------------------------


def _publication_record(publication: Publication) -> PublicationRecord:
    return PublicationRecord(
        source="europe_pmc",
        source_id=publication.source_id or publication.id,
        title=publication.title,
        abstract=publication.abstract,
        doi=publication.doi,
        pmid=publication.pmid,
        pmcid=publication.pmcid,
        publication_year=publication.publication_year,
        citation_metadata=dict(publication.citation_metadata or {}),
        raw_payload={},
    )


def _known_queries(ctx: StageContext) -> set[str]:
    return {
        str(search.query_hash)
        for search in ctx.repo.searches_for(ctx.session_id, limit=1000)
        if search.query_hash
    }


def discovery_stage(ctx: StageContext) -> dict[str, Any]:
    scope = Scope.model_validate(ctx.state.get("scope") or {})
    max_searches = int(ctx.state.get("budget", {}).get("searches", 0))
    if max_searches <= 0:
        return _skipped("discovery disabled", "the iteration budget allows no searches")

    open_gaps = ctx.open_gaps()
    questions = planning_mod.plan_questions(
        ctx.db,
        ctx.session_id,
        ctx.iteration.id,
        open_gaps,
        max_questions=min(3, max(max_searches, 1)),
    )
    planned_queries: list[str] = []
    for question in questions:
        planned_queries.extend(list(question.search_queries or [])[:2])
    if not planned_queries:
        planned_queries = [
            f"{text} {scope.objective}" for text in unanswered_questions(scope)[:max_searches]
        ]
    if not planned_queries:
        return _blocked(
            "nothing to search",
            "no open question produced a query; the evidence base is exhausted",
            report=DiscoveryReport().model_dump(mode="json"),
        )

    known = _known_queries(ctx)
    duplicates = duplicate_queries(
        planned_queries, already=[query for query in planned_queries if _hash(query) in known]
    )
    report = DiscoveryReport()
    for query in planned_queries:
        if len(report.queries) >= max_searches:
            report.skipped_queries.append(query)
            continue
        query_hash = _hash(query)
        if query_hash in known:
            report.skipped_queries.append(query)
            continue
        ctx.charge_budget(searches=1)
        known.add(query_hash)
        search_row = ResearchSearch(
            session_id=ctx.session_id,
            iteration_id=ctx.iteration.id,
            provider=str(getattr(ctx.searcher, "provider_name", "unknown")),
            query=query,
            query_hash=query_hash,
            parameters={
                "limit": int(getattr(ctx.settings, "research_max_publications_per_iteration", 20))
            },
        )
        ctx.db.add(search_row)
        ctx.db.flush()
        task = ctx.run_task("literature_search", f"Search: {query[:80]}", {"query": query})
        try:
            records = ctx.searcher.search(
                query,
                limit=int(getattr(ctx.settings, "research_max_publications_per_iteration", 20)),
            )
        except Exception as exc:  # noqa: BLE001 - a failed search is a reported limitation
            search_row.error = str(exc)[:500]
            search_row.result_count = 0
            ctx.db.commit()
            ctx.finish_task(task, {"error": search_row.error})
            report.errors.append(f"{query}: {exc}")
            continue
        terms = [term for term in query.replace(":", " ").split() if len(term) > 2]
        records = rank_publications(records, query_terms=terms)
        ingest = ingest_new_publications(ctx.db, records)
        search_row.result_count = len(records)
        search_row.new_count = int(ingest["new_count"])
        search_row.duplicate_count = int(ingest["duplicate_count"])
        search_row.returned_refs = [
            {"title": item.title, "doi": item.doi, "pmid": item.pmid} for item in ingest["ingested"]
        ]
        ctx.db.commit()
        ctx.finish_task(task, {"new": ingest["new_count"], "duplicates": ingest["duplicate_count"]})
        report.queries.append(query)
        report.searches_run += 1
        report.new_publications += int(ingest["new_count"])
        report.duplicate_publications += int(ingest["duplicate_count"])
        report.search_ids.append(search_row.id)
        report.publication_ids.extend(item.id for item in ingest["ingested"])
    ctx.set_state(planned_queries=planned_queries)
    ctx.emit(
        "workflow_discovery_completed",
        {
            "searches": report.searches_run,
            "new_publications": report.new_publications,
            "software": "deterministic",
        },
    )
    duplicated_all = bool(planned_queries) and not report.queries and not report.errors
    if duplicated_all:
        return _blocked(
            "every planned query was already searched",
            "no new query remains; repeating the same search would add no evidence",
            report=report.model_dump(mode="json"),
            all_duplicated=True,
        )
    return _ok(
        f"{report.searches_run} search(es), {report.new_publications} new publication(s)",
        report=report.model_dump(mode="json"),
        all_duplicated=False,
        duplicate_candidates=duplicates["all_duplicated"],
    )


def _hash(query: str) -> str:
    return hashlib.sha256(query.lower().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 5. verification
# ---------------------------------------------------------------------------


def verification_stage(ctx: StageContext) -> dict[str, Any]:
    discovery = DiscoveryReport.model_validate(
        ctx.previous(WorkflowStage.DISCOVERY).get("report") or {}
    )
    report = VerificationReport()
    if not discovery.publication_ids:
        return _skipped(
            "no new publication to verify",
            "discovery ingested nothing, so there is no source to verify",
            report=report.model_dump(mode="json"),
        )
    search_id = discovery.search_ids[-1] if discovery.search_ids else None
    for publication_id in discovery.publication_ids:
        publication = ctx.db.get(Publication, publication_id)
        if publication is None:  # pragma: no cover - ingest just created it
            continue
        candidates = candidates_from_publication(ctx.db, _publication_record(publication))
        created, duplicates, claims = persist_candidates(
            ctx.db,
            ctx.session_row,
            ctx.iteration,
            publication,
            candidates,
            search_id,
            repository=ctx.repo,
        )
        report.candidates_created += created
        report.candidates_duplicate += duplicates
        for claim in claims:
            verify_and_audit(ctx.db, claim)
            report.claim_ids.append(claim.id)
            if claim.status == CandidateClaimStatus.VERIFIED.value:
                report.verified += 1
                report.verified_claim_ids.append(claim.id)
            elif claim.status == CandidateClaimStatus.CONTRADICTORY.value:
                report.contradictory += 1
                report.contradictory_claim_ids.append(claim.id)
            else:
                report.insufficient += 1
    report.note = "verification is deterministic; a model summary cannot change a claim's status"
    task = ctx.run_task("verification", "Verify staged claims")
    ctx.finish_task(task, {"verified": report.verified, "created": report.candidates_created})
    ctx.emit(
        "workflow_claims_verified",
        {"verified": report.verified, "created": report.candidates_created},
    )
    if report.candidates_created == 0 and report.candidates_duplicate == 0:
        return _blocked(
            "no candidate claim was extracted from the new sources",
            "the sources carry no structured measurement for this objective",
            report=report.model_dump(mode="json"),
        )
    return _ok(
        f"{report.verified} verified, {report.contradictory} contradictory, "
        f"{report.insufficient} insufficient",
        report=report.model_dump(mode="json"),
    )


# ---------------------------------------------------------------------------
# workforce delegation (stages 6-9 share one run)
# ---------------------------------------------------------------------------


def ensure_workforce_run(ctx: StageContext) -> WorkforceRun | None:
    """Create (once per iteration) and execute the specialist run for this iteration.

    The run is executed with the operator's approval when one exists; without it the
    workforce pauses at ``AWAITING_APPROVAL`` and no report is produced — which is exactly
    what the workflow then reports.
    """

    existing = ctx.state.get("workforce_run_id")
    if existing:
        return ctx.workforce_record()
    scope = Scope.model_validate(ctx.state.get("scope") or {})
    run_id = f"wf-{ctx.session_id[:8]}-it{ctx.iteration_number:02d}"
    objective = scope.objective
    try:
        record = ctx.workforce.run(
            objective,
            run_id=run_id,
            approval=ctx.approver,
            target_key=ctx.inputs.get("target"),
            protein=ctx.inputs.get("protein"),
            dataset_id=ctx.inputs.get("dataset"),
            workload=ctx.inputs.get("workload"),
            items=int(ctx.inputs.get("items", 10)),
            include_literature=ctx.definition.include_literature,
            include_ml=ctx.definition.include_ml,
            include_hpc=ctx.definition.include_hpc,
            session_id=ctx.session_id,
        )
    except Exception as exc:  # noqa: BLE001 - a refused run is a reported limitation
        ctx.set_state(workforce_error=str(exc), workforce_run_id=None)
        return None
    ctx.set_state(
        workforce_run_id=record.run_id,
        workforce_state=record.state.value,
        workforce_plan_tasks=[node.task_id for node in record.nodes],
    )
    if ctx.definition.include_hpc and ctx.inputs.get("workload"):
        ctx.set_state(workload=str(ctx.inputs.get("workload")))
    return record


def _workforce_blocked(ctx: StageContext, who: str) -> dict[str, Any] | None:
    """Return a blocked result when the specialist run produced nothing."""

    record = ctx.workforce_record()
    if record is None:
        return _blocked(
            f"{who} unavailable",
            str(ctx.state.get("workforce_error") or "the workforce run could not be created"),
        )
    if record.state.value == "awaiting_approval":
        return _blocked(
            f"{who} awaiting approval",
            "the workforce run needs a named human approval before any worker starts",
        )
    return None


def protein_dossier_stage(ctx: StageContext) -> dict[str, Any]:
    protein = str(ctx.inputs.get("protein") or "").strip()
    if not protein:
        return _skipped(
            "no protein in scope", "no protein identifier was supplied for this workflow"
        )
    ensure_workforce_run(ctx)
    blocked = _workforce_blocked(ctx, "protein dossier")
    if blocked is not None:
        return blocked
    report = ctx.report("t3-protein")
    if report is None:
        return _blocked("protein dossier missing", "the protein worker produced no report")
    return _ok(
        report.answer[:200],
        payload=dict(report.payload),
        evidence_ids=report.evidence_ids,
        task_id=report.task_id,
        confidence=report.confidence,
        limitations=list(report.limitations),
    )


def dataset_model_audit_stage(ctx: StageContext) -> dict[str, Any]:
    ensure_workforce_run(ctx)
    blocked = _workforce_blocked(ctx, "dataset/model audit")
    if blocked is not None:
        return blocked
    dataset_report = ctx.report("t4-dataset")
    ml_report = ctx.report("t5-ml")
    predictions, models, artifacts, limitations = computational_outputs(
        ctx.db, ctx.inputs.get("target")
    )
    if dataset_report is None and ml_report is None:
        return _blocked(
            "nothing to audit",
            "no dataset identifier or trained model was available to the specialist run",
        )
    return _ok(
        "; ".join(
            item
            for item in (
                f"dataset: {dataset_report.answer[:120]}" if dataset_report else "",
                f"ml: {ml_report.answer[:120]}" if ml_report else "",
            )
            if item
        )
        or "audit complete",
        dataset=dict(dataset_report.payload) if dataset_report else None,
        ml=dict(ml_report.payload) if ml_report else None,
        dataset_answer=dataset_report.answer if dataset_report else None,
        ml_answer=ml_report.answer if ml_report else None,
        models=models,
        model_artifacts=[item.model_dump(mode="json") for item in artifacts],
        model_limitations=limitations,
        prediction_count=len(predictions),
        limitations=(
            list(dataset_report.limitations if dataset_report else [])
            + list(ml_report.limitations if ml_report else [])
            + limitations
        ),
    )


def hypotheses_stage(ctx: StageContext) -> dict[str, Any]:
    open_gaps = ctx.open_gaps(limit=50)
    contradictions = [
        claim
        for claim in ctx.repo.claims_for(ctx.session_id, limit=200)
        if claim.status == CandidateClaimStatus.CONTRADICTORY.value
    ][:3]
    created = hypothesis_mod.propose_hypotheses(
        ctx.db,
        ctx.session_id,
        gaps=open_gaps,
        contradictions=contradictions,
    )
    refreshed = hypothesis_mod.refresh_hypothesis_statuses(ctx.db, ctx.session_id)
    task = ctx.run_task("hypotheses", "Propose falsifiable hypotheses")
    ctx.finish_task(task, {"proposed": len(created)})
    return _ok(
        f"{len(created)} hypothesis/hypotheses proposed (none is a discovery)",
        proposed=len(created),
        refreshed=refreshed,
        statements=[item.statement[:400] for item in created],
    )


def experiment_design_stage(ctx: StageContext) -> dict[str, Any]:
    ml = ctx.previous(WorkflowStage.DATASET_MODEL_AUDIT).get("ml") or {}
    hpc_plan: dict[str, Any] = {}
    ensure_workforce_run(ctx)
    hpc_report = ctx.report("t6-hpc")
    if hpc_report is not None:
        hpc_plan = dict(hpc_report.payload)
    scope = Scope.model_validate(ctx.state.get("scope") or {})
    question = (
        scope.falsifiable_questions[0].question if scope.falsifiable_questions else scope.objective
    )
    approvals_required: list[ApprovalKind] = [
        kind for kind in ctx.definition.approvals if kind is not ApprovalKind.RUN
    ]
    if ml and ctx.definition.include_ml:
        design = ExperimentDesign(
            kind="training",
            question=question,
            config=dict(ml.get("config_summary") or {}),
            seeds=[int(seed) for seed in ml.get("seeds") or []],
            baseline=ml.get("baseline_run_id"),
            approvals_required=approvals_required,
            workforce_run_id=ctx.state.get("workforce_run_id"),
            source_task="t5-ml",
            limitations=["the design names a configuration; it says nothing about performance"],
        )
    elif hpc_plan and ctx.definition.include_hpc:
        design = ExperimentDesign(
            kind="hpc",
            question=question,
            config={"workload": ctx.inputs.get("workload"), "items": ctx.inputs.get("items", 10)},
            resource_estimates=list(hpc_plan.get("estimates") or []),
            job_dag=list(hpc_plan.get("job_dag") or []),
            approvals_required=approvals_required,
            workforce_run_id=ctx.state.get("workforce_run_id"),
            source_task="t6-hpc",
            limitations=["estimates are heuristic; they are not measured runtimes"],
        )
    else:
        design = ExperimentDesign(
            kind="analysis",
            question=question,
            config={},
            approvals_required=[],
            workforce_run_id=ctx.state.get("workforce_run_id"),
            limitations=["this workflow performs analysis only; nothing is executed"],
        )
    task = ctx.run_task("experiment_design", "Design the next experiment")
    ctx.finish_task(task, {"kind": design.kind, "seeds": len(design.seeds)})
    return _ok(
        f"{design.kind} design with {len(design.seeds)} seed(s) and "
        f"{len(design.approvals_required)} approval(s) required",
        design=design.model_dump(mode="json"),
    )


# ---------------------------------------------------------------------------
# 10. approval
# ---------------------------------------------------------------------------


def approval_stage(ctx: StageContext) -> dict[str, Any]:
    design = ExperimentDesign.model_validate(
        ctx.previous(WorkflowStage.EXPERIMENT_DESIGN).get("design") or {}
    )
    requests: list[ApprovalRequest] = []
    missing: list[str] = []
    record = ctx.workforce_record()
    produced_by = {report.produced_by for report in record.reports} if record else set()
    for kind in design.approvals_required:
        approver = str(ctx.approvals.get(kind.value) or "").strip()
        target = (
            str(ctx.inputs.get("workload") or design.config.get("workload") or "hpc")
            if kind is ApprovalKind.HPC_SUBMISSION
            else "training"
        )
        if not approver:
            requests.append(
                ApprovalRequest(
                    kind=kind,
                    target=target,
                    required_for=f"{design.kind} experiment in iteration {ctx.iteration_number}",
                    granted=False,
                    note="no approver was supplied for this approval kind",
                )
            )
            missing.append(kind.value)
            continue
        if approver in produced_by:
            raise ProtectedConstraintError(
                f"{approver!r} produced the plan this approval would cover; a worker may not "
                "approve its own output"
            )
        if record is None:
            missing.append(kind.value)
            requests.append(
                ApprovalRequest(
                    kind=kind,
                    target=target,
                    required_for=f"{design.kind} experiment",
                    granted=False,
                    note="the workforce run does not exist, so the approval cannot be recorded",
                )
            )
            continue
        try:
            if kind is ApprovalKind.HPC_SUBMISSION:
                ctx.workforce.approve_job(
                    record.run_id, workload=target, approver=approver, note="workflow approval"
                )
            elif kind is ApprovalKind.ML_TRAINING:
                ctx.workforce.approve_training(
                    record.run_id, approver=approver, note="workflow approval"
                )
            else:  # pragma: no cover - the catalogue only declares the two above
                raise ProtectedConstraintError(f"unsupported approval kind {kind.value}")
        except Exception as exc:  # noqa: BLE001 - a refused approval is reported
            requests.append(
                ApprovalRequest(
                    kind=kind,
                    target=target,
                    required_for=f"{design.kind} experiment",
                    granted=False,
                    note=str(exc)[:300],
                )
            )
            missing.append(kind.value)
            continue
        record_decision(
            ctx.db,
            session_id=ctx.session_id,
            decision_type=f"workflow_approval:{kind.value}",
            actor=approver,
            rationale=f"approved {design.kind} experiment for iteration {ctx.iteration_number}",
            metadata={"target": target, "workforce_run_id": record.run_id},
        )
        ctx.db.commit()
        requests.append(
            ApprovalRequest(
                kind=kind,
                target=target,
                required_for=f"{design.kind} experiment in iteration {ctx.iteration_number}",
                granted=True,
                approved_by=approver,
                recorded_at=_now().isoformat(),
            )
        )
    ctx.set_state(
        approvals=[item.model_dump(mode="json") for item in requests],
        approval_missing=missing,
    )
    task = ctx.run_task("approval", "Record human approvals")
    ctx.finish_task(task, {"granted": len(requests) - len(missing), "missing": missing})
    if missing:
        return _blocked(
            f"{len(missing)} approval(s) missing: {', '.join(missing)}",
            "a named human approval is required before anything is submitted or trained",
            approvals=[item.model_dump(mode="json") for item in requests],
            missing=missing,
        )
    return _ok(
        f"{len(requests)} approval(s) recorded",
        approvals=[item.model_dump(mode="json") for item in requests],
        missing=[],
    )


# ---------------------------------------------------------------------------
# 11. execution
# ---------------------------------------------------------------------------


def execution_stage(ctx: StageContext) -> dict[str, Any]:
    design = ExperimentDesign.model_validate(
        ctx.previous(WorkflowStage.EXPERIMENT_DESIGN).get("design") or {}
    )
    if design.kind == "analysis":
        return _skipped(
            "analysis-only workflow",
            "this workflow declares no compute to execute",
            submitted=[],
            training_runs=[],
        )
    if ctx.state.get("approval_missing"):
        return _blocked(
            "execution blocked on approval",
            "the required approvals were not granted; nothing was submitted",
            submitted=[],
            training_runs=[],
        )
    record = ctx.workforce_record()
    if record is None:
        return _blocked(
            "no workforce run to execute", str(ctx.state.get("workforce_error") or "run missing")
        )
    jobs = len(design.job_dag)
    if design.kind == "hpc" and jobs:
        ctx.charge_budget(hpc_jobs=float(jobs))
    resumed = ctx.workforce.resume(record.run_id)
    submitted: list[dict[str, Any]] = []
    training_runs: list[str] = []
    for report in resumed.reports:
        payload = report.payload or {}
        if report.role.value == "hpc_scientist":
            submitted.extend(dict(item) for item in payload.get("submitted_jobs") or [])
        if report.role.value == "ml_scientist":
            training_runs.extend(str(item) for item in payload.get("run_ids") or [])
    ctx.set_state(
        workforce_state=resumed.state.value,
        submitted_jobs=[item.get("job_id") for item in submitted],
        training_runs=training_runs,
    )
    task = ctx.run_task("execution", "Execute approved work")
    ctx.finish_task(task, {"submitted": len(submitted), "training_runs": len(training_runs)})
    ctx.emit(
        "workflow_execution_completed",
        {"submitted": len(submitted), "training_runs": len(training_runs)},
    )
    if not submitted and not training_runs:
        refused = [
            str(item.get("reason") or "")
            for report in resumed.reports
            for item in (report.payload or {}).get("refused_jobs") or []
        ]
        return _blocked(
            "nothing was executed",
            "; ".join(dict.fromkeys(reason for reason in refused if reason))
            or "no approved job or training run was produced",
            submitted=[],
            training_runs=[],
        )
    return _ok(
        f"{len(submitted)} job(s) submitted, {len(training_runs)} training run(s)",
        submitted=submitted,
        training_runs=training_runs,
        workforce_state=resumed.state.value,
    )


# ---------------------------------------------------------------------------
# 12. validation
# ---------------------------------------------------------------------------


def _artifact_refs(payload: Mapping[str, Any], job_id: str | None) -> list[ArtifactRef]:
    artifacts: list[ArtifactRef] = []
    for item in payload.get("artifacts") or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or item.get("path") or "").strip()
        if not name:
            continue
        sha = item.get("sha256") or item.get("checksum")
        artifacts.append(
            ArtifactRef(
                kind=str(item.get("kind") or "output"),
                name=name[:300],
                path=str(item.get("path") or "") or None,
                sha256=str(sha) if sha else None,
                bytes=int(item["bytes"]) if isinstance(item.get("bytes"), int) else None,
                produced_by=str(item.get("produced_by") or "hpc")[:160],
                run_id=job_id,
                checksum_absent_reason=(
                    None if sha else "the job record carries no checksum for this artifact"
                ),
            )
        )
    return artifacts


def validation_stage(ctx: StageContext) -> dict[str, Any]:
    execution = ctx.previous(WorkflowStage.EXECUTION)
    submitted = list(execution.get("submitted") or [])
    training_runs = [str(item) for item in execution.get("training_runs") or []]
    quantitative: list[QuantitativeResult] = []
    artifacts: list[ArtifactRef] = []
    failed: list[FailedOperation] = []
    checks: dict[str, Any] = {"jobs_checked": 0, "runs_checked": 0, "checksum_mismatches": 0}

    for job in submitted:
        job_id = str(job.get("job_id") or "")
        if not job_id:
            continue
        checks["jobs_checked"] += 1
        listing = _call(ctx, "hpc.list_job_artifacts", {"job_id": job_id})
        if not listing.ok:
            failed.append(
                FailedOperation(
                    stage=WorkflowStage.VALIDATION,
                    operation=f"list artifacts for {job_id}",
                    state=OperationState.UNAVAILABLE,
                    reason=str(listing.error or "artifact listing unavailable"),
                    tool="hpc.list_job_artifacts",
                    run_id=job_id,
                )
            )
            continue
        refs = _artifact_refs(listing.output, job_id)
        artifacts.extend(refs)
        for ref in refs:
            if not ref.sha256:
                continue
            verified = _call(
                ctx,
                "hpc.verify_artifact_checksum",
                {"job_id": job_id, "path": ref.path, "sha256": ref.sha256},
            )
            if verified.ok and verified.output.get("match") is False:
                checks["checksum_mismatches"] += 1
                failed.append(
                    FailedOperation(
                        stage=WorkflowStage.VALIDATION,
                        operation=f"verify {ref.name}",
                        state=OperationState.FAILED,
                        reason="the artifact checksum does not match the job record",
                        tool="hpc.verify_artifact_checksum",
                        run_id=job_id,
                    )
                )

    for run_id in training_runs:
        checks["runs_checked"] += 1
        uncertainty = _call(ctx, "ml.uncertainty", {"run_id": run_id})
        half_width = None
        if uncertainty.ok:
            value = uncertainty.output.get("half_width")
            if isinstance(value, (int, float)):
                half_width = float(value)
        payload = _ml_payload(ctx)
        seeds = [int(seed) for seed in payload.get("seeds") or []]
        for metric, value in (payload.get("metrics") or {}).items():
            if not isinstance(value, (int, float)):
                continue
            quantitative.append(
                QuantitativeResult(
                    metric=str(metric),
                    value=float(value),
                    denominator=max(len(seeds), 1),
                    denominator_unit="seeds",
                    uncertainty=half_width,
                    uncertainty_kind="conformal_half_width" if half_width is not None else None,
                    uncertainty_absent_reason=(
                        None
                        if half_width is not None
                        else "the uncertainty tool returned no calibrated half-width for this run"
                    ),
                    basis="measured",
                    run_ids=[run_id],
                    tool="ml.training_execute",
                    source_ids=["t5-ml"],
                    note=(
                        f"baseline {payload.get('baseline_run_id')}"
                        if payload.get("baseline_run_id")
                        else ""
                    ),
                )
            )
    if not quantitative and (submitted or training_runs):
        failed.append(
            FailedOperation(
                stage=WorkflowStage.VALIDATION,
                operation="metrics",
                state=OperationState.UNAVAILABLE,
                reason=(
                    "the execution produced artifacts but no metric with a denominator; no "
                    "number is reported"
                ),
            )
        )
    ctx.set_state(
        validation_quantitative=[item.model_dump(mode="json") for item in quantitative],
        validation_artifacts=[item.model_dump(mode="json") for item in artifacts],
    )
    task = ctx.run_task("validation", "Validate metrics and artifacts")
    ctx.finish_task(task, checks)
    if not submitted and not training_runs:
        return _skipped(
            "nothing executed, so nothing to validate",
            "no job or training run was executed in this iteration",
            quantitative=[],
            artifacts=[],
            failed=[item.model_dump(mode="json") for item in failed],
            checks=checks,
        )
    return _ok(
        f"{len(quantitative)} metric(s) and {len(artifacts)} artifact(s) validated",
        quantitative=[item.model_dump(mode="json") for item in quantitative],
        artifacts=[item.model_dump(mode="json") for item in artifacts],
        failed=[item.model_dump(mode="json") for item in failed],
        checks=checks,
    )


def _ml_payload(ctx: StageContext) -> dict[str, Any]:
    report = ctx.report("t5-ml")
    return dict(report.payload) if report is not None else {}


def _call(ctx: StageContext, tool: str, arguments: dict[str, Any]) -> ToolCallResult:
    """Call the tool gateway, charging one tool call, and never raising."""

    try:
        ctx.charge_budget(tool_calls=1)
    except Exception as exc:  # noqa: BLE001 - budget refusal becomes an unavailable call
        return ToolCallResult(tool=tool, status="denied", error=str(exc))
    try:
        return ctx.gateway.call(tool, arguments)
    except Exception as exc:  # noqa: BLE001 - a failing tool is a reported limitation
        return ToolCallResult(tool=tool, status="failed", error=str(exc))


# ---------------------------------------------------------------------------
# 13. critique
# ---------------------------------------------------------------------------


def critique_stage(ctx: StageContext) -> dict[str, Any]:
    record = ctx.workforce_record()
    findings: list[dict[str, Any]] = []
    blocking: list[str] = []
    if record is not None and record.critique is not None:
        findings.extend(item.model_dump(mode="json") for item in record.critique.findings)
        blocking.extend(record.critique.blocking)
    auditor = ctx.report("t9-audit")
    if auditor is not None:
        for item in (auditor.payload or {}).get("findings") or []:
            findings.append(dict(item))
        blocking.extend(
            str(item.get("message") or item.get("code"))
            for item in (auditor.payload or {}).get("findings") or []
            if str(item.get("severity")) == "blocking"
        )
    verification = VerificationReport.model_validate(
        ctx.previous(WorkflowStage.VERIFICATION).get("report") or {}
    )
    discovery = DiscoveryReport.model_validate(
        ctx.previous(WorkflowStage.DISCOVERY).get("report") or {}
    )
    if discovery.searches_run and not verification.verified_claim_ids:
        findings.append(
            {
                "code": "no_verified_evidence",
                "severity": "high",
                "subject": "evidence",
                "message": (
                    f"{discovery.searches_run} search(es) produced no verified claim; the "
                    "iteration supports no finding"
                ),
                "evidence_ids": [],
            }
        )
    for report in record.reports if record else []:
        if report.status is not ReportStatus.OK:
            findings.append(
                {
                    "code": f"report_{report.status.value}",
                    "severity": "medium",
                    "subject": report.task_id,
                    "message": report.answer[:300],
                    "evidence_ids": list(report.evidence_ids),
                }
            )
    verdict = "blocked" if blocking else "pass"
    ctx.set_state(critique={"verdict": verdict, "blocking": blocking, "findings": findings})
    task = ctx.run_task("critique", "Independent scientific critique")
    ctx.finish_task(task, {"verdict": verdict, "findings": len(findings)})
    if blocking:
        return _blocked(
            f"critique blocked publication: {'; '.join(blocking[:3])}",
            "the independent auditor refused to support the synthesis",
            verdict=verdict,
            blocking=blocking,
            findings=findings,
        )
    return _ok(
        f"critique passed with {len(findings)} finding(s)",
        verdict=verdict,
        blocking=[],
        findings=findings,
    )


# ---------------------------------------------------------------------------
# 14. synthesis + dossier
# ---------------------------------------------------------------------------


def synthesis_stage(ctx: StageContext) -> dict[str, Any]:
    scope = Scope.model_validate(ctx.state.get("scope") or {})
    verification = VerificationReport.model_validate(
        ctx.previous(WorkflowStage.VERIFICATION).get("report") or {}
    )
    discovery = DiscoveryReport.model_validate(
        ctx.previous(WorkflowStage.DISCOVERY).get("report") or {}
    )
    validation = ctx.previous(WorkflowStage.VALIDATION)
    critique = ctx.previous(WorkflowStage.CRITIQUE)
    approval = ctx.previous(WorkflowStage.APPROVAL)
    record = ctx.workforce_record()
    bundle = collect_evidence(ctx.db, ctx.session_id)
    predictions, models, model_artifacts, model_limitations = computational_outputs(
        ctx.db, ctx.inputs.get("target")
    )
    artifacts = [
        ArtifactRef.model_validate(item) for item in ctx.state.get("validation_artifacts") or []
    ] + model_artifacts
    quantitative = [
        QuantitativeResult.model_validate(item)
        for item in ctx.state.get("validation_quantitative") or []
    ]
    failed: list[FailedOperation] = []
    for stage in ctx.definition.stages:
        result = ctx.previous(stage)
        if _status_of(result) in {
            StageStatus.BLOCKED.value,
            StageStatus.FAILED.value,
            StageStatus.UNAVAILABLE.value,
        }:
            failed.append(
                FailedOperation(
                    stage=stage,
                    operation=stage.value,
                    state=(
                        OperationState.BLOCKED
                        if _status_of(result) == StageStatus.BLOCKED.value
                        else OperationState.UNAVAILABLE
                    ),
                    reason=str(result.get("blocked_reason") or result.get("summary") or "blocked"),
                    run_id=ctx.state.get("workforce_run_id"),
                )
            )
    failed.extend(FailedOperation.model_validate(item) for item in validation.get("failed") or [])
    limitations: list[str] = list(model_limitations)
    if record is not None:
        limitations.extend(record.limitations)
    if not verification.verified_claim_ids:
        limitations.append(
            "no claim was verified in this iteration; findings are limited to stored records"
        )
    if discovery.searches_run == 0:
        limitations.append("no new source was retrieved in this iteration")
    limitations.extend(
        f"critique finding: {item.get('message')}"
        for item in critique.get("findings") or []
        if item.get("severity") in {"high", "blocking"}
    )
    progress = _progress(ctx, verification=verification, discovery=discovery)
    decision = ctx.state.get("decision") or {}
    from enzyme_x.workflow.contracts import IterationDecision

    published = str(critique.get("verdict") or "pass") != "blocked"
    if not published:
        limitations.append(
            "publication blocked by the independent critique: "
            + "; ".join(str(item) for item in critique.get("blocking") or [])
        )

    dossier = build_dossier(
        bundle=bundle,
        scope=scope,
        workflow=WorkflowType(scope.workflow),
        session_id=ctx.session_id,
        iteration=ctx.iteration_number,
        stage_status={
            stage.value: _status_of(ctx.previous(stage)) for stage in ctx.definition.stages
        },
        scorecard=dict(ctx.state.get("scorecard") or {}),
        progress=progress,
        decision=IterationDecision.model_validate(decision)
        if decision
        else _pending_decision(progress),
        budget=_budget(ctx),
        usage=_usage(ctx),
        started_at=ctx.iteration.started_at.isoformat() if ctx.iteration.started_at else None,
        open_questions=[str(getattr(item, "title", "") or "") for item in ctx.open_gaps(limit=20)],
        status=(
            "blocked"
            if not published
            else "completed_with_limitations"
            if limitations or failed
            else "completed"
        ),
        publish=published,
        stop_reason=_stop_reason(ctx),
        workforce=record,
        approvals=[
            ApprovalRequest.model_validate(item) for item in approval.get("approvals") or []
        ],
        validation_results=quantitative,
        artifacts=artifacts,
        stage_failures=failed,
        limitations=limitations,
        predictions=predictions,
        models=models,
    )
    root = _dossier_root(ctx)
    existing = {item.get("dossier_id") for item in dossier_files(root, ctx.session_id)}
    export = export_dossier(dossier, root, allow_overwrite=dossier.dossier_id in existing)
    ctx.set_state(
        dossier_id=dossier.dossier_id,
        dossier_checksum=dossier.checksum,
        dossier_json=export.json_path,
        dossier_markdown=export.markdown_path,
    )
    ctx.emit(
        "workflow_dossier_written",
        {
            "dossier_id": dossier.dossier_id,
            "checksum": dossier.checksum,
            "findings": len(dossier.findings),
        },
    )
    task = ctx.run_task("synthesis", "Synthesise the iteration")
    ctx.finish_task(task, {"dossier_id": dossier.dossier_id})
    return _ok(
        f"dossier {dossier.dossier_id} with {len(dossier.findings)} finding(s) and "
        f"{len(dossier.quantitative_results)} quantitative result(s)",
        dossier_id=dossier.dossier_id,
        checksum=dossier.checksum,
        json_path=export.json_path,
        markdown_path=export.markdown_path,
        findings=len(dossier.findings),
        quantitative_results=len(dossier.quantitative_results),
        failed_operations=len(dossier.failed_operations),
        evidence_ids=dossier.evidence_ids,
        dossier_status=dossier.status,
    )


def apply_stop_to_dossier(ctx: StageContext) -> dict[str, Any] | None:
    """Re-seal the iteration dossier with the decision's stop reason.

    The synthesis stage runs before the decision, so the reason it stopped is only known
    afterwards. The dossier is re-sealed rather than patched in place: the checksum always
    covers the final content.
    """

    path = ctx.state.get("dossier_json")
    if not path:
        return None
    root = _dossier_root(ctx)
    dossier = load_dossier(Path(path))
    reason = _stop_reason(ctx)
    status = dossier.status
    if dossier.status != "blocked":
        if reason is StopReason.APPROVAL_UNAVAILABLE:
            status = "paused"
        elif reason is StopReason.OBJECTIVE_SATISFIED:
            status = "completed"
        elif reason is not None:
            status = "completed_with_limitations"
    updated = dossier.model_copy(update={"stop_reason": reason, "status": status}).seal()
    export = export_dossier(updated, root, allow_overwrite=True)
    ctx.set_state(
        dossier_checksum=updated.checksum,
        dossier_status=status,
        dossier_stop=reason.value if reason else None,
    )
    return {
        "dossier_id": updated.dossier_id,
        "checksum": export.checksum,
        "status": status,
        "stop_reason": reason.value if reason else None,
    }


def _progress(ctx: StageContext, *, verification: VerificationReport, discovery: DiscoveryReport):
    return classify_progress(
        iteration=ctx.iteration_number,
        verification=verification,
        discovery=discovery,
        applied_experiment_ids=list(ctx.state.get("applied_experiments") or []),
        scorecard=dict(ctx.state.get("scorecard") or {}),
        dossier_written=True,
    )


def _pending_decision(progress: Any):
    from enzyme_x.workflow.contracts import IterationDecision
    from enzyme_x.workflow.semantics import IterationVerdict

    return IterationDecision(
        verdict=IterationVerdict.CONTINUE,
        rationale="decision not yet computed",
        plateau_iterations=0,
    )


def _budget(ctx: StageContext):
    from enzyme_x.workflow.contracts import IterationBudget

    return IterationBudget.model_validate(ctx.state.get("budget") or {})


def _usage(ctx: StageContext):
    from enzyme_x.workflow.contracts import BudgetUsage

    return BudgetUsage.model_validate(ctx.state.get("usage") or {})


def _stop_reason(ctx: StageContext) -> StopReason | None:
    reason = ctx.state.get("stop_reason")
    if not reason:
        return None
    try:
        return StopReason(str(reason))
    except ValueError:  # pragma: no cover - defensive
        return None


def _dossier_root(ctx: StageContext) -> Path:
    configured = getattr(ctx.settings, "workflow_path", None)
    root = Path(configured) if configured else Path(ctx.settings.data_dir) / "workflow"
    return root / "dossiers"


# ---------------------------------------------------------------------------
# 15. scorecard
# ---------------------------------------------------------------------------


def scorecard_stage(ctx: StageContext) -> dict[str, Any]:
    after = scoring.all_indicators(ctx.db, ctx.session_id)
    before = dict(ctx.iteration.indicators_before or {})
    card = scoring.scorecard(before, after)
    ctx.iteration.indicators_after = after
    ctx.iteration.scorecard = card
    verification = VerificationReport.model_validate(
        ctx.previous(WorkflowStage.VERIFICATION).get("report") or {}
    )
    scope = Scope.model_validate(ctx.state.get("scope") or {})
    criteria: list[SuccessCriterion] = []
    for criterion in scope.success_criteria:
        satisfied: bool | None = None
        if "verified claim" in criterion.statement:
            satisfied = len(verification.verified_claim_ids) > 0
        elif "citation" in criterion.statement:
            satisfied = bool(verification.verified_claim_ids)
        criteria.append(criterion.model_copy(update={"satisfied": satisfied}))
    scope = scope.model_copy(update={"success_criteria": criteria})
    ctx.set_state(
        scorecard=card,
        scope=scope.model_dump(mode="json"),
        success_satisfied=bool(criteria) and all(item.satisfied is True for item in criteria),
    )
    ctx.db.commit()
    task = ctx.run_task("scorecard", "Update the EGIR scorecard")
    ctx.finish_task(task, {"evidence": card.get("evidence")})
    return _ok(
        f"evidence={card.get('evidence')}, dataset_quality={card.get('dataset_quality')}, "
        f"prediction_quality={card.get('prediction_quality')}, "
        f"uncertainty={card.get('uncertainty')}",
        scorecard=card,
        indicators=after,
        success_satisfied=bool(criteria) and all(item.satisfied is True for item in criteria),
    )


# ---------------------------------------------------------------------------
# 16. iteration decision
# ---------------------------------------------------------------------------


def iteration_decision_stage(ctx: StageContext) -> dict[str, Any]:
    from enzyme_x.workflow import progress as progress_mod

    scope = Scope.model_validate(ctx.state.get("scope") or {})
    verification = VerificationReport.model_validate(
        ctx.previous(WorkflowStage.VERIFICATION).get("report") or {}
    )
    discovery = DiscoveryReport.model_validate(
        ctx.previous(WorkflowStage.DISCOVERY).get("report") or {}
    )
    progress = _progress(ctx, verification=verification, discovery=discovery)
    history = [progress_mod.ProgressRecord.model_validate(item) for item in ctx.history]
    stage_failures: dict[str, int] = {}
    for statuses in [ctx.state.get("stage_failures") or {}]:
        for stage, status in (statuses or {}).items():
            if status in {StageStatus.FAILED.value, StageStatus.UNAVAILABLE.value}:
                stage_failures[stage] = stage_failures.get(stage, 0) + 1
    decision = progress_mod.decide(
        scope=scope,
        progress=progress,
        history=[*history, progress],
        budget_exhausted=list(ctx.state.get("budget_exhausted") or []),
        approval_missing=bool(ctx.state.get("approval_missing")),
        evidence_insufficient=_evidence_insufficient(ctx, verification, discovery),
        searches_all_duplicated=bool(ctx.previous(WorkflowStage.DISCOVERY).get("all_duplicated")),
        stage_failures=stage_failures,
        success_satisfied=bool(ctx.state.get("success_satisfied")),
        iteration=ctx.iteration_number,
        current_iteration=ctx.iteration_number,
        searched_queries=list(ctx.state.get("planned_queries") or []),
        open_questions=[str(getattr(item, "title", "") or "") for item in ctx.open_gaps(limit=20)],
    )
    ctx.set_state(
        decision=decision.model_dump(mode="json"),
        progress=progress.model_dump(mode="json"),
        stop_reason=decision.reason.value if decision.reason else None,
        next_task=decision.next_task,
    )
    task = ctx.run_task("iteration_decision", "Decide: continue or stop")
    ctx.finish_task(task, {"verdict": decision.verdict.value, "reason": decision.reason})
    summary = (
        f"{decision.verdict.value}: {decision.reason.value}"
        if decision.reason
        else f"{decision.verdict.value}"
    )
    return _ok(
        summary,
        decision=decision.model_dump(mode="json"),
        progress=progress.model_dump(mode="json"),
    )


def _evidence_insufficient(
    ctx: StageContext, verification: VerificationReport, discovery: DiscoveryReport
) -> bool:
    scope = Scope.model_validate(ctx.state.get("scope") or {})
    if verification.verified_claim_ids:
        return False
    bundle = collect_evidence(ctx.db, ctx.session_id)
    if bundle.verified_claims:
        return False
    audit = ctx.previous(WorkflowStage.EVIDENCE_AUDIT).get("audit") or {}
    baseline = int(audit.get("verified_claims") or 0)
    searched = discovery.searches_run > 0 or bool(discovery.skipped_queries)
    return baseline == 0 and searched and scope.stop_criteria.min_verified_evidence > 0


#: Stage function registry, keyed by stage.
STAGE_FUNCTIONS: dict[WorkflowStage, Callable[[StageContext], dict[str, Any]]] = {
    WorkflowStage.SCOPE: scope_stage,
    WorkflowStage.EVIDENCE_AUDIT: evidence_audit_stage,
    WorkflowStage.GAP_IDENTIFICATION: gap_stage,
    WorkflowStage.DISCOVERY: discovery_stage,
    WorkflowStage.VERIFICATION: verification_stage,
    WorkflowStage.PROTEIN_DOSSIER: protein_dossier_stage,
    WorkflowStage.DATASET_MODEL_AUDIT: dataset_model_audit_stage,
    WorkflowStage.HYPOTHESES: hypotheses_stage,
    WorkflowStage.EXPERIMENT_DESIGN: experiment_design_stage,
    WorkflowStage.APPROVAL: approval_stage,
    WorkflowStage.EXECUTION: execution_stage,
    WorkflowStage.VALIDATION: validation_stage,
    WorkflowStage.CRITIQUE: critique_stage,
    WorkflowStage.SYNTHESIS: synthesis_stage,
    WorkflowStage.SCORECARD: scorecard_stage,
    WorkflowStage.ITERATION_DECISION: iteration_decision_stage,
}
