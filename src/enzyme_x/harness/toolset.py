"""Canonical harness tools — thin typed adapters over existing services.

Every handler in this module delegates to an already-implemented Enzyme-X
function; none of them re-implements a scientific algorithm. The ``service``
field of each :class:`ToolSpec` names that function and a test asserts it
resolves, so the adapter cannot drift into a parallel implementation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from enzyme_x.core.enums import CandidateClaimStatus, EvidenceType
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.harness.contracts import HarnessRunOptions, ToolRisk
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.harness.serialization import to_jsonable
from enzyme_x.harness.tools import ArgsModel, ToolContext, ToolRegistry, ToolSpec


# -- argument models ---------------------------------------------------------
class EmptyArgs(ArgsModel):
    """Tools scoped entirely to the caller's EGIR session."""


class LimitArgs(ArgsModel):
    limit: int = Field(default=25, ge=1, le=200)


class PlanQuestionsArgs(ArgsModel):
    max_questions: int = Field(default=3, ge=1, le=10)


class VerifyPendingClaimsArgs(ArgsModel):
    limit: int = Field(default=5, ge=1, le=10)


class ClaimArgs(ArgsModel):
    claim_id: str = Field(min_length=1, max_length=36)


class ReviewClaimArgs(ArgsModel):
    claim_id: str = Field(min_length=1, max_length=36)
    action: Literal["accepted", "rejected", "needs_clarification", "contradictory", "deferred"]
    rationale: str = Field(default="", max_length=2000)


class ApplyClaimArgs(ArgsModel):
    claim_id: str = Field(min_length=1, max_length=36)


class SearchLiteratureArgs(ArgsModel):
    query: str = Field(min_length=3, max_length=400)
    limit: int = Field(default=5, ge=1, le=25)


class ProteinArgs(ArgsModel):
    identifier: str = Field(min_length=1, max_length=100)


class TargetArgs(ArgsModel):
    target_key: str | None = Field(default=None, max_length=100)
    limit: int = Field(default=10, ge=1, le=50)


def _session_or_raise(ctx: ToolContext) -> Any:
    from enzyme_x.core.exceptions import NotFoundError

    row = ResearchRepository(ctx.db).get_session(ctx.session_id)
    if row is None:
        raise NotFoundError("research_session", ctx.session_id)
    return row


def _iteration_id(ctx: ToolContext, session_row: Any) -> str | None:
    if ctx.iteration_id:
        return ctx.iteration_id
    iterations = ResearchRepository(ctx.db).iterations_for(session_row.id)
    return iterations[-1].id if iterations else None


def _claim_brief(claim: Any) -> dict[str, Any]:
    return {
        "claim_id": claim.id,
        "status": claim.status,
        "review_status": claim.review_status,
        "endpoint": claim.endpoint,
        "value": claim.value,
        "unit": claim.unit,
        "substrate_name": claim.substrate_name,
        "protein_id": claim.protein_id,
        "publication_id": claim.publication_id,
        "evidence_type": claim.evidence_type,
        "eligibility": dict(claim.eligibility or {}),
    }


# -- handlers ----------------------------------------------------------------
def _session_overview(_args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.research.orchestrator import ResearchOrchestrator

    summary = ResearchOrchestrator(ctx.db, ctx.settings).session_summary(ctx.session_id)
    return {
        "session_id": summary["session_id"],
        "status": summary["status"],
        "current_iteration": summary["current_iteration"],
        "open_gaps": summary["open_gaps"],
        "claims_by_status": summary["claims_by_status"],
        "pending_human_review": summary["pending_human_review"],
        "indicators": summary["indicators"],
        "note": "Read-only EGIR summary; no state was changed by this call.",
    }


def _knowledge_indicators(_args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.research import scoring

    _session_or_raise(ctx)
    return {
        "indicators": scoring.all_indicators(ctx.db, ctx.session_id),
        "evidence_class": EvidenceType.COMPUTATIONAL.value,
        "note": "Derived indicators over the indexed dataset, not measurements.",
    }


def _detect_gaps(_args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.database.research_models import ResearchEvent
    from enzyme_x.research import gaps as gap_mod

    session_row = _session_or_raise(ctx)
    iteration_number = max(int(session_row.current_iteration or 0), 1)
    detected = gap_mod.detect_gaps(ctx.db)
    persisted = gap_mod.persist_gaps(
        ctx.db, ctx.session_id, detected, iteration_number=iteration_number
    )
    ctx.db.add(
        ResearchEvent(
            session_id=ctx.session_id,
            event_type="harness_gaps_detected",
            payload={**persisted, "run_id": ctx.run_id},
        )
    )
    ctx.db.commit()
    return {
        "detected": len(detected),
        "persisted": persisted,
        "iteration_number": iteration_number,
        "note": "Gaps are derived indicators; they are not evidence claims.",
    }


def _list_open_gaps(args: LimitArgs, ctx: ToolContext) -> dict[str, Any]:
    repo = ResearchRepository(ctx.db)
    rows = [
        gap
        for gap in repo.gaps_for(ctx.session_id, limit=args.limit)
        if gap.status not in {"resolved", "archived"}
    ]
    return {
        "count": len(rows),
        "gaps": [
            {
                "gap_id": gap.id,
                "gap_key": gap.gap_key,
                "category": gap.category,
                "title": gap.title,
                "priority": gap.priority,
                "priority_score": gap.priority_score,
                "status": gap.status,
            }
            for gap in rows
        ],
    }


def _plan_questions(args: PlanQuestionsArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.research import planning as planning_mod

    session_row = _session_or_raise(ctx)
    repo = ResearchRepository(ctx.db)
    open_gaps = [
        gap
        for gap in repo.gaps_for(ctx.session_id, limit=100)
        if gap.status not in {"resolved", "archived"}
    ]
    if not open_gaps:
        return {
            "questions_planned": 0,
            "questions": [],
            "note": "No open knowledge gaps; no questions were created.",
        }
    created = planning_mod.plan_questions(
        ctx.db,
        ctx.session_id,
        _iteration_id(ctx, session_row),
        open_gaps,
        max_questions=args.max_questions,
    )
    return {
        "questions_planned": len(created),
        "questions": [
            {
                "question_id": row.id,
                "question": row.question,
                "priority": row.priority,
                "search_queries": list(row.search_queries or []),
            }
            for row in created
        ],
        "note": "Questions are planned research steps, not findings.",
    }


def _list_pending_claims(args: LimitArgs, ctx: ToolContext) -> dict[str, Any]:
    repo = ResearchRepository(ctx.db)
    claims = [
        claim
        for claim in repo.claims_for(ctx.session_id, limit=args.limit)
        if claim.status
        in {
            CandidateClaimStatus.DISCOVERED.value,
            CandidateClaimStatus.PENDING_VERIFICATION.value,
        }
    ]
    return {"count": len(claims), "claims": [_claim_brief(claim) for claim in claims]}


def _verify_pending_claims(args: VerifyPendingClaimsArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.research.verification import verify_and_audit

    repo = ResearchRepository(ctx.db)
    pending = [
        claim
        for claim in repo.claims_for(ctx.session_id, limit=200)
        if claim.status
        in {
            CandidateClaimStatus.DISCOVERED.value,
            CandidateClaimStatus.PENDING_VERIFICATION.value,
        }
    ][: args.limit]
    results: list[dict[str, Any]] = []
    for claim in pending:
        outcome = verify_and_audit(ctx.db, claim)
        results.append(
            {
                "claim_id": claim.id,
                "status": claim.status,
                "review_status": claim.review_status,
                "verdict": (outcome.get("verification") or {}).get("verdict"),
                "checks_failed": [
                    check["name"]
                    for check in (outcome.get("verification") or {}).get("checks", [])
                    if not check.get("passed")
                ],
                "eligible_for_experiment": bool(
                    (outcome.get("eligibility") or {}).get("eligible_for_experiment")
                ),
            }
        )
    ctx.db.commit()
    return {
        "verified": len(results),
        "claims": results,
        "note": (
            "Verification is deterministic; it never promotes a claim to an "
            "experiment and never marks anything experimentally validated."
        ),
    }


def _verify_claim(args: ClaimArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.core.exceptions import NotFoundError
    from enzyme_x.research.verification import verify_and_audit

    claim = ResearchRepository(ctx.db).get_claim(args.claim_id)
    if claim is None:
        raise NotFoundError("candidate_claim", args.claim_id)
    outcome = verify_and_audit(ctx.db, claim)
    ctx.db.commit()
    return {
        "claim_id": claim.id,
        "status": claim.status,
        "review_status": claim.review_status,
        "verification": outcome.get("verification"),
        "eligibility": outcome.get("eligibility"),
    }


def _review_claim(args: ReviewClaimArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.policy.contracts import Principal
    from enzyme_x.research.governance import review_claim

    # This surface belongs to a harness run, i.e. a model-backed agent. The principal is
    # therefore an agent: the policy layer refuses human-only review actions here, whatever
    # the actor string or the surrounding prompt claims.
    review = review_claim(
        ctx.db,
        args.claim_id,
        reviewer=ctx.actor,
        action=args.action,
        rationale=args.rationale,
        session_id=ctx.session_id,
        principal=Principal.agent("harness", session_id=ctx.session_id),
    )
    return {
        "review_id": review.id,
        "claim_id": args.claim_id,
        "action": args.action,
        "new_status": review.new_status,
        "reviewer": ctx.actor,
        "note": "Recorded as an EGIR research decision; reversible by a new review.",
    }


def _apply_claim(args: ApplyClaimArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.policy.contracts import Principal
    from enzyme_x.research.governance import apply_claim

    experiment = apply_claim(
        ctx.db,
        args.claim_id,
        actor=ctx.actor,
        principal=Principal.agent("harness", session_id=ctx.session_id),
    )
    return {
        "claim_id": args.claim_id,
        "experiment_id": experiment.id,
        "protein_id": experiment.protein_id,
        "endpoint": experiment.endpoint,
        "value": experiment.value,
        "unit": experiment.unit,
        "applied_by": ctx.actor,
        "note": (
            "A verified + human/policy-approved claim became a trusted experiment "
            "through the EGIR governance path; the decision is recorded."
        ),
    }


def _search_literature(args: SearchLiteratureArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.database.research_models import ResearchEvent, ResearchSearch
    from enzyme_x.research.retrieval import (
        EuropePMCSearcher,
        ingest_new_publications,
        rank_publications,
    )

    session_row = _session_or_raise(ctx)
    searcher = ctx.injected("searcher") or EuropePMCSearcher()
    search_row = ResearchSearch(
        session_id=ctx.session_id,
        iteration_id=_iteration_id(ctx, session_row),
        provider=getattr(searcher, "provider_name", "unknown"),
        query=args.query,
        query_hash=hashlib.sha256(args.query.lower().encode()).hexdigest(),
        parameters={"limit": args.limit, "run_id": ctx.run_id},
    )
    ctx.db.add(search_row)
    ctx.db.flush()
    try:
        records = searcher.search(args.query, limit=args.limit)
    except Exception as exc:  # noqa: BLE001 - record the failure, keep provenance
        search_row.error = str(exc)[:500]
        search_row.result_count = 0
        ctx.db.commit()
        raise
    terms = [term for term in args.query.replace(":", " ").split() if len(term) > 2]
    ranked = rank_publications(records, query_terms=terms)
    ingested = ingest_new_publications(ctx.db, ranked)
    search_row.result_count = len(ranked)
    search_row.new_count = ingested["new_count"]
    search_row.duplicate_count = ingested["duplicate_count"]
    search_row.returned_refs = [
        {"title": pub.title, "doi": pub.doi, "pmid": pub.pmid} for pub in ingested["ingested"]
    ]
    ctx.db.add(
        ResearchEvent(
            session_id=ctx.session_id,
            event_type="harness_literature_search",
            payload={
                "run_id": ctx.run_id,
                "query": args.query,
                "new": ingested["new_count"],
                "duplicates": ingested["duplicate_count"],
            },
        )
    )
    ctx.db.commit()
    return {
        "query": args.query,
        "provider": getattr(searcher, "provider_name", "unknown"),
        "result_count": len(ranked),
        "new_publications": ingested["new_count"],
        "duplicates": ingested["duplicate_count"],
        "publications": [
            {"publication_id": pub.id, "title": pub.title, "doi": pub.doi}
            for pub in ingested["ingested"][: args.limit]
        ],
        "evidence_class": EvidenceType.LITERATURE_ASSERTION.value,
        "note": (
            "Publication metadata only; no measurements were created and no "
            "claims were verified by this call."
        ),
    }


def _run_iteration(_args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.research.orchestrator import ResearchOrchestrator

    orchestrator = ResearchOrchestrator(ctx.db, ctx.settings, searcher=ctx.injected("searcher"))
    iteration = orchestrator.run_iteration(ctx.session_id)
    return {
        "iteration_id": iteration.id,
        "number": iteration.number,
        "state": iteration.state,
        "result": iteration.result,
        "scorecard": iteration.scorecard,
        "note": (
            "A full EGIR iteration ran under EGIR budgets; all evidence it "
            "produced remains staged until governance acts on it."
        ),
    }


def _protein_describe(args: ProteinArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.core.exceptions import NotFoundError
    from enzyme_x.database.repositories import ProteinRepository
    from enzyme_x.research_agents.agents import protein_context

    protein = ProteinRepository(ctx.db).resolve(args.identifier)
    if protein is None:
        raise NotFoundError("protein", args.identifier)
    context = protein_context(ctx.db, protein)
    return {
        "protein_id": protein.id,
        "uniprot_accession": protein.uniprot_accession,
        "context": context,
        "note": "Read-only Phase 2 context (descriptors, embeddings, structures).",
    }


def _dataset_status(args: TargetArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.prediction.service import PredictionService

    service = PredictionService(ctx.db, ctx.settings)
    datasets = service.list_datasets(args.target_key)[: args.limit]
    return {
        "target_key": args.target_key,
        "datasets": to_jsonable(datasets),
        "evidence_class": EvidenceType.COMPUTATIONAL.value,
        "note": "Dataset readiness metadata; not a scientific result.",
    }


def _model_status(args: TargetArgs, ctx: ToolContext) -> dict[str, Any]:
    from enzyme_x.prediction.service import PredictionService

    service = PredictionService(ctx.db, ctx.settings)
    models = service.list_models(args.target_key)[: args.limit]
    champion = None
    if args.target_key:
        model = service.select_champion(args.target_key)
        champion = to_jsonable(model.get("model_id") if isinstance(model, dict) else model)
    return {
        "target_key": args.target_key,
        "models": to_jsonable(models),
        "champion_model_id": champion,
        "evidence_class": EvidenceType.COMPUTATIONAL.value,
        "note": (
            "Model registry metadata only. Predictions are computational and "
            "must never be read as experimental measurements."
        ),
    }


# -- registration ------------------------------------------------------------
@dataclass(frozen=True)
class ToolSet:
    registry: ToolRegistry
    options_defaults: HarnessRunOptions


_SPECS: tuple[tuple[ToolSpec, Any], ...] = (
    (
        ToolSpec(
            name="research.session_overview",
            summary="Read the authoritative EGIR session summary (status, gaps, claims).",
            risk=ToolRisk.READ_ONLY,
            input_model=EmptyArgs,
            service="enzyme_x.research.orchestrator.ResearchOrchestrator.session_summary",
            evidence_class=EvidenceType.UNKNOWN,
            scopes=("research:read",),
        ),
        _session_overview,
    ),
    (
        ToolSpec(
            name="research.knowledge_indicators",
            summary="Compute EGIR evidence/dataset/predictive indicators (read-only).",
            risk=ToolRisk.READ_ONLY,
            input_model=EmptyArgs,
            service="enzyme_x.research.scoring.all_indicators",
            evidence_class=EvidenceType.COMPUTATIONAL,
            scopes=("research:read",),
            limitations=("Indicators describe the indexed dataset only.",),
        ),
        _knowledge_indicators,
    ),
    (
        ToolSpec(
            name="research.detect_gaps",
            summary="Run deterministic gap rules and upsert open knowledge gaps.",
            risk=ToolRisk.STAGED_WRITE,
            input_model=EmptyArgs,
            service="enzyme_x.research.gaps.detect_gaps",
            evidence_class=EvidenceType.UNKNOWN,
            scopes=("research:write",),
            limitations=(
                "Gaps are derived indicators, not evidence.",
                "Persistence uses research.gaps.persist_gaps.",
            ),
        ),
        _detect_gaps,
    ),
    (
        ToolSpec(
            name="research.list_open_gaps",
            summary="List open knowledge gaps for the session (read-only).",
            risk=ToolRisk.READ_ONLY,
            input_model=LimitArgs,
            service="enzyme_x.database.repositories.ResearchRepository.gaps_for",
            scopes=("research:read",),
        ),
        _list_open_gaps,
    ),
    (
        ToolSpec(
            name="research.plan_questions",
            summary="Turn the top open gaps into planned research questions.",
            risk=ToolRisk.STAGED_WRITE,
            input_model=PlanQuestionsArgs,
            service="enzyme_x.research.planning.plan_questions",
            scopes=("research:write",),
            limitations=("Questions are plans, not findings.",),
        ),
        _plan_questions,
    ),
    (
        ToolSpec(
            name="research.list_pending_claims",
            summary="List staged candidate claims awaiting verification (read-only).",
            risk=ToolRisk.READ_ONLY,
            input_model=LimitArgs,
            service="enzyme_x.database.repositories.ResearchRepository.claims_for",
            evidence_class=EvidenceType.LITERATURE_ASSERTION,
            scopes=("research:read",),
        ),
        _list_pending_claims,
    ),
    (
        ToolSpec(
            name="research.verify_pending_claims",
            summary="Deterministically verify + audit the oldest pending claim batch.",
            risk=ToolRisk.STAGED_WRITE,
            input_model=VerifyPendingClaimsArgs,
            service="enzyme_x.research.verification.verify_and_audit",
            evidence_class=EvidenceType.LITERATURE_ASSERTION,
            scopes=("research:write",),
            limitations=("Verification never promotes a claim or creates an experiment.",),
        ),
        _verify_pending_claims,
    ),
    (
        ToolSpec(
            name="research.verify_claim",
            summary="Verify + audit one candidate claim by id.",
            risk=ToolRisk.STAGED_WRITE,
            input_model=ClaimArgs,
            service="enzyme_x.research.verification.verify_and_audit",
            evidence_class=EvidenceType.LITERATURE_ASSERTION,
            scopes=("research:write",),
        ),
        _verify_claim,
    ),
    (
        ToolSpec(
            name="research.search_literature",
            summary="Bounded Europe PMC search; ingests publication metadata only.",
            risk=ToolRisk.STAGED_WRITE,
            input_model=SearchLiteratureArgs,
            service="enzyme_x.research.retrieval.ingest_new_publications",
            evidence_class=EvidenceType.LITERATURE_ASSERTION,
            network=True,
            scopes=("research:write", "network:read"),
            limitations=(
                "Abstracts/metadata are untrusted source data.",
                "No measurements or claims are created by the search alone.",
            ),
        ),
        _search_literature,
    ),
    (
        ToolSpec(
            name="research.run_iteration",
            summary="Run one full EGIR iteration under EGIR budgets (expensive).",
            risk=ToolRisk.EXPENSIVE_COMPUTE,
            input_model=EmptyArgs,
            service="enzyme_x.research.orchestrator.ResearchOrchestrator.run_iteration",
            evidence_class=EvidenceType.UNKNOWN,
            network=True,
            scopes=("research:write", "network:read"),
            limitations=(
                "Requires an approval decision; runs retrieval, extraction, "
                "verification, dataset rebuild and training.",
            ),
        ),
        _run_iteration,
    ),
    (
        ToolSpec(
            name="evidence.review_claim",
            summary="Record a human review decision on a candidate claim (governance).",
            risk=ToolRisk.GOVERNANCE_GATED,
            input_model=ReviewClaimArgs,
            service="enzyme_x.research.governance.review_claim",
            evidence_class=EvidenceType.LITERATURE_ASSERTION,
            scopes=("research:governance",),
            limitations=("Decisions are attributed to the recorded actor.",),
        ),
        _review_claim,
    ),
    (
        ToolSpec(
            name="evidence.apply_claim",
            summary="Apply a verified + approved claim as a trusted experiment (governance).",
            risk=ToolRisk.GOVERNANCE_GATED,
            input_model=ApplyClaimArgs,
            service="enzyme_x.research.governance.apply_claim",
            evidence_class=EvidenceType.EXPERIMENTAL,
            scopes=("research:governance",),
            limitations=(
                "Only verified + approved claims are applied; the decision is recorded.",
                "Rollback archives the experiment through governance, never deletes it.",
            ),
        ),
        _apply_claim,
    ),
    (
        ToolSpec(
            name="protein.describe",
            summary="Read-only Protein Intelligence context for one protein.",
            risk=ToolRisk.READ_ONLY,
            input_model=ProteinArgs,
            service="enzyme_x.research_agents.agents.protein_context",
            evidence_class=EvidenceType.COMPUTATIONAL,
            scopes=("research:read", "protein:read"),
        ),
        _protein_describe,
    ),
    (
        ToolSpec(
            name="prediction.dataset_status",
            summary="List Phase 3 prediction datasets and readiness (read-only).",
            risk=ToolRisk.READ_ONLY,
            input_model=TargetArgs,
            service="enzyme_x.prediction.service.PredictionService.list_datasets",
            evidence_class=EvidenceType.COMPUTATIONAL,
            requires=("sklearn",),
            scopes=("prediction:read",),
        ),
        _dataset_status,
    ),
    (
        ToolSpec(
            name="prediction.model_status",
            summary="List registered prediction models and champions (read-only).",
            risk=ToolRisk.READ_ONLY,
            input_model=TargetArgs,
            service="enzyme_x.prediction.service.PredictionService.list_models",
            evidence_class=EvidenceType.COMPUTATIONAL,
            requires=("sklearn",),
            scopes=("prediction:read",),
            limitations=("Predictions are computational, never experimental labels.",),
        ),
        _model_status,
    ),
)


def register_default_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register every canonical tool on ``registry`` (fails on duplicates)."""
    for spec, handler in _SPECS:
        registry.register(spec, handler)
    return registry


def build_default_registry(
    policy: HarnessPolicy | None = None, *, on_invocation: Any = None
) -> ToolRegistry:
    """Build a registry with the default policy and the canonical toolset."""
    registry = ToolRegistry(policy or HarnessPolicy(), on_invocation=on_invocation)
    return register_default_tools(registry)


_RISK_CACHE: dict[str, ToolRisk] = {}


def tool_risk(name: str) -> ToolRisk | None:
    """Return the risk class of a registered tool (cached)."""
    if not _RISK_CACHE:
        _RISK_CACHE.update({spec.name: spec.risk for spec, _ in _SPECS})
    return _RISK_CACHE.get(name)


def default_run_options() -> HarnessRunOptions:
    return HarnessRunOptions()


def utc_now() -> datetime:
    return datetime.now(UTC)
