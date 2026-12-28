"""Governance: decisions, application, promotion, rollback (Phase 4 §1/§14).

Human authority is preserved at every irreversible step:

- Accepting a claim is a recorded ``ResearchDecision`` (human or policy).
- Applying a verified+approved claim creates an ``Experiment`` row via the
  SAME Phase 3 eligibility rules (gates evaluated on rebuild).
- Champion promotion defaults to human review; auto-promotion only when
  config allows AND margin vs incumbent is met.
- Rollback archives the applied experiment (never deletes); Phase 3
  dataset/model/version records are immutable history.

Since Milestone 11 every one of those steps also meets the central policy layer
(:mod:`enzyme_x.policy`). The gate runs *before* the write and cannot be waived by a caller
arguing in prose: reviewing a claim and promoting a model are human actions, and applying an
approved claim is a proposal-service action.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import (
    CandidateClaimStatus,
    ProposalStatus,
    ReviewAction,
)
from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.models import Experiment
from enzyme_x.database.prediction_models import RegisteredModel
from enzyme_x.database.research_models import (
    CandidateClaim,
    ClaimReview,
    DatasetChangeProposal,
    ResearchDecision,
    ResearchEvent,
)
from enzyme_x.policy.contracts import Principal
from enzyme_x.policy.services import (
    gate_claim_review,
    gate_claim_staging,
    gate_model_promotion,
)
from enzyme_x.prediction.data.units import convert as unit_convert
from enzyme_x.prediction.targets.registry import get_target


def _event(
    session: Session, session_id: str | None, event_type: str, payload: dict[str, Any]
) -> None:
    session.add(
        ResearchEvent(
            session_id=session_id,
            event_type=event_type,
            payload=dict(payload),
        )
    )


def record_decision(
    session: Session,
    *,
    session_id: str | None,
    decision_type: str,
    actor: str,
    claim_id: str | None = None,
    proposal_id: str | None = None,
    rationale: str = "",
    metadata: dict[str, Any] | None = None,
) -> ResearchDecision | None:
    # Decisions are session-scoped records (session_id is NOT NULL). Actions
    # taken outside a research session (e.g. a bare CLI champion promotion)
    # are recorded on their own rows (status/promoted_at) instead.
    if session_id is None:
        return None
    decision = ResearchDecision(
        session_id=session_id,
        decision_type=decision_type,
        rationale=rationale,
        decided_by=actor,
        payload={**(metadata or {}), "claim_id": claim_id, "proposal_id": proposal_id},
    )
    session.add(decision)
    session.flush()
    return decision


def review_claim(
    session: Session,
    claim_id: str,
    *,
    reviewer: str,
    action: str,
    rationale: str = "",
    session_id: str | None = None,
    principal: Principal | None = None,
) -> ClaimReview:
    """Record a human review decision on a candidate claim.

    ``principal`` defaults to an operator because every first-party caller of this function is
    a human surface (CLI, API). Agent-facing surfaces pass an agent principal explicitly, and
    the policy layer then refuses the call: a worker cannot approve its own claim.
    """

    reviewer_principal = principal or Principal.operator(reviewer)
    gate_claim_review(reviewer_principal, claim_id=claim_id)
    claim = session.get(CandidateClaim, claim_id)
    if claim is None:
        raise NotFoundError("candidate_claim", claim_id)
    if action not in {a.value for a in ReviewAction}:
        from enzyme_x.core.exceptions import DataValidationError

        raise DataValidationError("Unsupported review action.", {"action": action})
    previous_status = claim.status
    previous_review_status = claim.review_status
    review = ClaimReview(
        session_id=session_id or claim.session_id,
        claim_id=claim_id,
        reviewer=reviewer,
        action=action,
        reason=rationale,
        previous_status=previous_status,
        previous_review_status=previous_review_status,
    )
    session.add(review)
    status_map = {
        ReviewAction.ACCEPTED.value: CandidateClaimStatus.APPROVED.value,
        ReviewAction.REJECTED.value: CandidateClaimStatus.REJECTED.value,
        ReviewAction.NEEDS_CLARIFICATION.value: CandidateClaimStatus.INSUFFICIENT_INFORMATION.value,
        ReviewAction.CONTRADICTORY.value: CandidateClaimStatus.CONTRADICTORY.value,
    }
    review_status_map = {
        ReviewAction.ACCEPTED.value: "approved",
        ReviewAction.REJECTED.value: "rejected",
        ReviewAction.NEEDS_CLARIFICATION.value: "needs_clarification",
        ReviewAction.CONTRADICTORY.value: "contradictory",
        ReviewAction.DEFERRED.value: "deferred",
    }
    if action in status_map:
        claim.status = status_map[action]
    claim.review_status = review_status_map[action]
    review.new_status = claim.status
    review.new_review_status = claim.review_status
    record_decision(
        session,
        session_id=session_id or claim.session_id,
        decision_type=f"claim_review:{action}",
        actor=reviewer,
        claim_id=claim_id,
        rationale=rationale,
    )
    _event(session, claim.session_id, "claim_reviewed", {"claim_id": claim_id, "action": action})
    session.commit()
    return review


def eligibility_of(claim: CandidateClaim) -> bool:
    eligibility = claim.eligibility or {}
    return bool(eligibility.get("eligible_for_experiment"))


def apply_claim(
    session: Session,
    claim_id: str,
    *,
    actor: str,
    principal: Principal | None = None,
) -> Experiment:
    """Create a trusted Experiment from a verified+approved candidate.

    Converts the raw value to the target canonical unit via the Phase 3
    converter; repository-level duplicate guard preserved (idempotent).

    The policy layer treats this as a proposal-service action: it is allowed for an agent
    only because the claim it applies already carries a human review, which the checks below
    re-verify. Direct creation of a trusted experiment stays human-only.
    """
    gate_claim_staging(principal or Principal.operator(actor), claim_id=claim_id, project="")
    claim = session.get(CandidateClaim, claim_id)
    if claim is None:
        raise NotFoundError("candidate_claim", claim_id)
    if claim.applied_experiment_id:
        existing = session.get(Experiment, claim.applied_experiment_id)
        if existing is not None:
            return existing
    if claim.status != CandidateClaimStatus.APPROVED.value:
        from enzyme_x.core.exceptions import DataValidationError

        raise DataValidationError(
            "Claim must be approved before application.",
            {"claim_id": claim_id, "status": claim.status},
        )
    if not eligibility_of(claim):
        from enzyme_x.core.exceptions import DataValidationError

        raise DataValidationError(
            "Claim is not eligible to become an experiment.",
            {"claim_id": claim_id, "eligibility": claim.eligibility},
        )
    target_key = (claim.verification or {}).get("mapped_target")
    target = get_target(target_key) if target_key else None
    if target is None or claim.value is None:
        from enzyme_x.core.exceptions import DataValidationError

        raise DataValidationError(
            "Claim has no mapped target/value for application.",
            {"claim_id": claim_id, "mapped_target": target_key},
        )
    conversion = unit_convert(
        float(claim.value),
        claim.unit,
        expected_dimension=target.dimension,
        expected_canonical_unit=target.canonical_unit,
    )
    if not conversion.ok:
        from enzyme_x.core.exceptions import DataValidationError

        raise DataValidationError(
            "Claim unit cannot be converted to the target canonical unit.",
            {"claim_id": claim_id, "reason": conversion.reason},
        )
    conditions = claim.conditions or {}
    experiment = Experiment(
        protein_id=claim.protein_id,
        substrate_id=claim.substrate_id,
        publication_id=claim.publication_id,
        material_category=claim.material_category or "unknown",
        endpoint=str(claim.endpoint or target_key),
        value=float(claim.value),
        value_text=claim.value_text,
        unit=claim.unit,
        normalized_value=float(conversion.normalized_value or 0.0),
        normalized_unit=target.canonical_unit,
        temperature_c=conditions.get("temperature_c"),
        ph=conditions.get("ph"),
        duration_value=conditions.get("duration_value"),
        duration_unit=conditions.get("duration_unit"),
        enzyme_concentration_value=conditions.get("enzyme_concentration_value"),
        enzyme_concentration_unit=conditions.get("enzyme_concentration_unit"),
        assay_method=claim.assay_method,
        conditions=dict(conditions),
        degradation_products=list(claim.degradation_products or []),
        limitations=(
            f"Applied from research candidate claim {claim.id}; raw "
            f"{claim.value} {claim.unit} converted to {conversion.normalized_value} "
            f"{target.canonical_unit} ({conversion.method}); requires human review."
        ),
        evidence_type=claim.evidence_type,
        source="autonomous_research_candidate",
        source_location={"candidate_claim_id": claim.id, "session_id": claim.session_id},
    )
    session.add(experiment)
    session.flush()
    claim.applied_experiment_id = experiment.id
    session.commit()
    session.refresh(experiment)
    record_decision(
        session,
        session_id=claim.session_id,
        decision_type="claim_applied",
        actor=actor,
        claim_id=claim.id,
        rationale=f"Experiment {experiment.id} created from approved candidate.",
    )
    _event(
        session,
        claim.session_id,
        "claim_applied",
        {"claim_id": claim.id, "experiment_id": experiment.id},
    )
    session.commit()
    return experiment


def rollback_claim(
    session: Session, claim_id: str, *, actor: str, rationale: str = ""
) -> dict[str, Any]:
    """Archive (never delete) the applied experiment and restore claim."""
    from enzyme_x.database.repositories import PredictionRepository

    claim = session.get(CandidateClaim, claim_id)
    if claim is None:
        raise NotFoundError("candidate_claim", claim_id)
    experiment_id = claim.applied_experiment_id
    if not experiment_id:
        return {"claim_id": claim_id, "experiment_id": None, "action": "nothing_to_rollback"}
    experiment = session.get(Experiment, experiment_id)
    archived_datasets = 0
    if experiment is not None:
        note = f"[archived by autonomous-research rollback by {actor}] {rationale}".strip()
        experiment.limitations = f"{experiment.limitations or ''} {note}".strip()
        experiment.source = f"{experiment.source}:archived"
        datasets = PredictionRepository(session).list_datasets(limit=200)
        for dataset in datasets:
            if dataset.status == "ready":
                dataset.status = "archived"
                archived_datasets += 1
    claim.applied_experiment_id = None
    claim.status = CandidateClaimStatus.VERIFIED.value
    claim.review_status = "pending"
    session.commit()
    record_decision(
        session,
        session_id=claim.session_id,
        decision_type="claim_rollback",
        actor=actor,
        claim_id=claim_id,
        rationale=rationale,
        metadata={"experiment_id": experiment_id, "datasets_archived": archived_datasets},
    )
    session.commit()
    return {
        "claim_id": claim_id,
        "experiment_id": experiment_id,
        "datasets_archived": archived_datasets,
        "action": "rolled_back",
    }


def _model_rmse(model: Any) -> float | None:
    manifest = model.manifest or {}
    oof = manifest.get("oof_metrics") or manifest.get("oof") or {}
    value = oof.get("rmse")
    return float(value) if value is not None else None


def maybe_promote_champion(
    session: Session,
    *,
    settings: Any,
    session_id: str | None = None,
    actor: str = "autonomous_research",
) -> dict[str, Any]:
    """Promote a challenger only under the configured governance policy.

    Compares candidate registered models against the incumbent champion by
    out-of-fold RMSE from the stored manifest. Defaults: human review
    (``research_auto_promote_champion=False``) and a 2% relative margin.
    """
    from enzyme_x.database.repositories import PredictionRepository

    repo = PredictionRepository(session)
    promoted: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    auto = bool(getattr(settings, "research_auto_promote_champion", False))
    required_margin = float(getattr(settings, "research_promotion_margin", 0.02))
    candidates = repo.list_models(status="candidate", limit=200)
    targets = sorted({c.target_key for c in candidates})
    for target_key in targets:
        champion = repo.champion_for(target_key)
        champion_rmse = _model_rmse(champion) if champion is not None else None
        challengers = [
            c for c in candidates if c.target_key == target_key and _model_rmse(c) is not None
        ]
        if not challengers:
            continue
        best = min(challengers, key=lambda c: float(_model_rmse(c) or 0.0))
        best_rmse = float(_model_rmse(best) or 0.0)
        if champion is None:
            margin = 1.0
            reason = "no_incumbent_requires_human_review"
        elif champion_rmse:
            margin = (champion_rmse - best_rmse) / abs(champion_rmse)
            reason = "margin_below_threshold"
        else:
            margin = 0.0
            reason = "incumbent_without_oof_rmse"
        allowed = auto and margin >= required_margin and margin > 0
        if not allowed:
            pending.append(
                {
                    "target": target_key,
                    "candidate_model": best.id,
                    "reason": reason if auto else "auto_promotion_disabled",
                    "margin": margin,
                    "candidate_rmse": best_rmse,
                    "champion_rmse": champion_rmse,
                }
            )
            continue
        if champion is not None:
            champion.status = "archived"
        best.status = "champion"
        session.commit()
        promoted.append({"target": target_key, "model": best.id, "margin": margin})
        record_decision(
            session,
            session_id=session_id,
            decision_type="champion_promoted",
            actor=actor,
            rationale=f"Target {target_key} margin {margin} >= {required_margin}.",
            metadata={"model_id": best.id},
        )
        session.commit()
    return {"promoted": promoted, "pending_human_review": pending}


def resolve_proposal(
    session: Session,
    proposal_id: str,
    *,
    actor: str,
    action: str,
    rationale: str = "",
) -> DatasetChangeProposal:
    from enzyme_x.core.exceptions import DataValidationError

    proposal = session.get(DatasetChangeProposal, proposal_id)
    if proposal is None:
        raise NotFoundError("dataset_change_proposal", proposal_id)
    if action == "approve":
        proposal.approval_status = ProposalStatus.APPROVED.value
    elif action == "reject":
        proposal.approval_status = ProposalStatus.REJECTED.value
    else:
        raise DataValidationError("Unsupported proposal action.", {"action": action})
    session.commit()
    session.refresh(proposal)
    record_decision(
        session,
        session_id=proposal.session_id,
        decision_type=f"proposal_{proposal.approval_status}",
        actor=actor,
        proposal_id=proposal_id,
        rationale=rationale,
    )
    session.commit()
    return proposal


def promote_model_manual(
    session: Session,
    model_id: str,
    *,
    actor: str,
    session_id: str | None = None,
    principal: Principal | None = None,
) -> RegisteredModel:
    gate_model_promotion(principal or Principal.operator(actor), model_key=model_id)
    model = session.get(RegisteredModel, model_id)
    if model is None:
        raise NotFoundError("prediction_model", model_id)
    from enzyme_x.database.repositories import PredictionRepository

    repo = PredictionRepository(session)
    incumbent = repo.champion_for(model.target_key)
    if incumbent is not None and incumbent.id != model.id:
        incumbent.status = "archived"
    model.status = "champion"
    session.commit()
    session.refresh(model)
    record_decision(
        session,
        session_id=session_id,
        decision_type="champion_promoted",
        actor=actor,
        rationale=f"Manual champion promotion for {model.target_key}.",
        metadata={"model_id": model_id},
    )
    session.commit()
    return model
