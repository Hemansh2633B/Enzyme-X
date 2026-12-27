"""Structured research cycle (Sprint 6D, §12) over existing components.

Each stage has an explicit input/output schema, a deterministic
executor built from *already-verified* subsystems (gaps, planning,
retrieval, verification, protein intelligence, prediction service,
active-learning recommender, governance), an evidence class, and a
human-review gate where the science demands one. Stages are
independently executable; a failed stage raises/returns an explicit
failure record without corrupting completed stages.

The cycle never: promotes predictions to labels, applies claims
without approval, or invents evidence. ``approved_evidence_update``
is the only stage that mutates experimental records, and it delegates
to governance.apply_claim which itself requires prior review.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

CYCLE_STAGES: tuple[str, ...] = (
    "research_question",
    "literature_retrieval",
    "evidence_extraction",
    "claim_verification",
    "contradiction_analysis",
    "knowledge_gap_identification",
    "protein_intelligence",
    "prediction_uncertainty",
    "active_learning_selection",
    "research_prioritisation",
    "human_review",
    "approved_evidence_update",
)

# Evidence class per stage output (never blended; see science governance).
STAGE_EVIDENCE_CLASS = {
    "research_question": "hypothesis",
    "literature_retrieval": "literature_claim",
    "evidence_extraction": "literature_claim",
    "claim_verification": "literature_claim",
    "contradiction_analysis": "literature_claim",
    "knowledge_gap_identification": "computational",
    "protein_intelligence": "computational",
    "prediction_uncertainty": "computational",
    "active_learning_selection": "computational",
    "research_prioritisation": "computational",
    "human_review": "governance",
    "approved_evidence_update": "experimental",
}


@dataclass(frozen=True)
class StageSpec:
    name: str
    input_schema: str
    output_schema: str
    evidence_class: str
    requires_human_review: bool = False


STAGE_SPECS: dict[str, StageSpec] = {
    name: StageSpec(
        name=name,
        input_schema="dict (stage-specific, documented per executor)",
        output_schema="dict with status + evidence_class + provenance",
        evidence_class=STAGE_EVIDENCE_CLASS[name],
        requires_human_review=name in {"human_review", "approved_evidence_update"},
    )
    for name in CYCLE_STAGES
}


@dataclass
class StageResult:
    stage: str
    status: str  # completed | failed | skipped | awaiting_human_review
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    evidence_class: str = "computational"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "evidence_class": self.evidence_class,
        }


def prioritise_computation(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """§24 cost-aware ordering of proposed computational actions.

    Each action: {kind, estimated_cost_units, justification}. Ordering
    tiers: evidence retrieval (1) < structure/embedding retrieval (2) <
    cached-embedding reuse (3) < lightweight inference (4) < expensive
    independent comparisons (5) < structure prediction (6) < additional
    structural investigation (7). Ties break by cost then name —
    deterministic and inspectable.
    """
    tier_of = {
        "evidence_retrieval": 1,
        "structure_retrieval": 2,
        "embedding_retrieval": 2,
        "embedding_reuse": 3,
        "lightweight_inference": 4,
        "model_comparison": 5,
        "structure_prediction": 6,
        "structural_investigation": 7,
    }
    ordered = sorted(
        actions,
        key=lambda a: (
            tier_of.get(str(a.get("kind")), 8),
            float(a.get("estimated_cost_units") or 0.0),
            str(a.get("kind")),
        ),
    )
    return [
        {**a, "priority_rank": i + 1, "tier": tier_of.get(str(a.get("kind")), 8)}
        for i, a in enumerate(ordered)
    ]


class ResearchCycle:
    """Executes individual cycle stages against a session."""

    def __init__(self, session: Session, settings: Any = None) -> None:
        self.session = session
        self.settings = settings

    # -- stage executors -------------------------------------------------
    def stage_research_question(self, payload: dict[str, Any]) -> StageResult:
        """Input: {gap_id} or {objective}. Output: question spec (§13)."""
        from enzyme_x.research.planning import question_for_gap

        if payload.get("gap_id"):
            from enzyme_x.database.research_models import KnowledgeGap

            gap = self.session.get(KnowledgeGap, payload["gap_id"])
            if gap is None:
                return StageResult("research_question", "failed", error="unknown gap_id")
            spec = question_for_gap(self.session, gap)
        else:
            spec = {
                "question": str(payload.get("objective") or ""),
                "objective": str(payload.get("objective") or ""),
            }
        return StageResult(
            "research_question", "completed", {"question_spec": spec}, evidence_class="hypothesis"
        )

    def stage_knowledge_gaps(self, payload: dict[str, Any]) -> StageResult:
        from enzyme_x.research.gaps import detect_gaps

        gaps = detect_gaps(self.session)
        return StageResult(
            "knowledge_gap_identification",
            "completed",
            {
                "gap_count": len(gaps),
                "top_gaps": [
                    {
                        "gap_key": g["gap_key"],
                        "category": g["category"],
                        "priority_score": g["priority_score"],
                        "title": g["title"],
                    }
                    for g in gaps[:10]
                ],
            },
            evidence_class="computational",
        )

    def stage_protein_intelligence(self, payload: dict[str, Any]) -> StageResult:
        from enzyme_x.research_agents.agents import protein_context

        protein_id = payload.get("protein_id")
        if not protein_id:
            return StageResult("protein_intelligence", "failed", error="protein_id required")
        from enzyme_x.database.models import Protein

        protein = self.session.get(Protein, protein_id)
        if protein is None:
            return StageResult("protein_intelligence", "failed", error="unknown protein_id")
        return StageResult(
            "protein_intelligence",
            "completed",
            {"context": protein_context(self.session, protein)},
            evidence_class="computational",
        )

    def stage_prediction(self, payload: dict[str, Any]) -> StageResult:
        """Prediction + uncertainty + applicability domain, or honest absence."""
        if self.settings is None:
            from enzyme_x.config import get_settings

            self.settings = get_settings()
        from enzyme_x.prediction.service import PredictionService

        service = PredictionService(self.session, settings=self.settings)
        try:
            result = service.predict(
                protein_id=payload["protein_id"],
                target_key=payload.get("target_key", "tpa_release"),
            )
        except Exception as exc:  # noqa: BLE001 - stage failure is data, not a crash
            return StageResult(
                "prediction_uncertainty",
                "failed",
                {"reason": str(exc)},
                evidence_class="computational",
            )
        return StageResult(
            "prediction_uncertainty",
            "completed",
            {
                "prediction": result.get("prediction"),
                "unit": result.get("unit"),
                "interval": [result.get("interval_lower"), result.get("interval_upper")],
                "domain_status": result.get("domain_status"),
                "model_id": result.get("model_id"),
                "warnings": result.get("warnings"),
                "note": "Computational prediction; not an experimental measurement.",
            },
            evidence_class="computational",
        )

    def stage_active_learning(self, payload: dict[str, Any]) -> StageResult:
        if self.settings is None:
            from enzyme_x.config import get_settings

            self.settings = get_settings()
        from enzyme_x.active_learning.service import recommend

        run = recommend(
            self.session,
            self.settings,
            target_key=payload.get("target_key"),
            strategy=payload.get("strategy", "combined"),
            batch_size=int(payload.get("batch_size", 10)),
            use_predictions=bool(payload.get("use_predictions", True)),
            max_per_cluster=payload.get("max_per_cluster"),
            cost_budget=payload.get("cost_budget"),
        )
        return StageResult(
            "active_learning_selection",
            "completed",
            {
                "run_id": run.id,
                "strategy": run.strategy,
                "candidate_count": run.candidate_count,
                "selected_count": run.selected_count,
                "summary": run.summary,
            },
            evidence_class="computational",
        )

    def stage_prioritisation(self, payload: dict[str, Any]) -> StageResult:
        actions = payload.get("actions") or []
        return StageResult(
            "research_prioritisation",
            "completed",
            {"ordered_actions": prioritise_computation(list(actions))},
            evidence_class="computational",
        )

    def stage_human_review(self, payload: dict[str, Any]) -> StageResult:
        """Gate: never auto-approves. Records awaiting state for reviewers."""
        return StageResult(
            "human_review",
            "awaiting_human_review",
            {
                "pending": payload.get("pending", {}),
                "note": (
                    "Human review required before evidence promotion, dataset "
                    "version change, champion promotion or scientific conclusions."
                ),
            },
            evidence_class="governance",
        )

    def run_stage(self, stage: str, payload: dict[str, Any] | None = None) -> StageResult:
        payload = payload or {}
        dispatch: dict[str, Callable[[dict[str, Any]], StageResult]] = {
            "research_question": self.stage_research_question,
            "knowledge_gap_identification": self.stage_knowledge_gaps,
            "protein_intelligence": self.stage_protein_intelligence,
            "prediction_uncertainty": self.stage_prediction,
            "active_learning_selection": self.stage_active_learning,
            "research_prioritisation": self.stage_prioritisation,
            "human_review": self.stage_human_review,
        }
        executor = dispatch.get(stage)
        if executor is None:
            return StageResult(
                stage,
                "skipped",
                {
                    "reason": (
                        f"stage {stage!r} is executed by the EGIR orchestrator "
                        "(literature/verification/governance steps); see "
                        "docs/autonomous-research/RESEARCH_ORCHESTRATION.md"
                    )
                },
                evidence_class=STAGE_EVIDENCE_CLASS.get(stage, "computational"),
            )
        try:
            return executor(payload)
        except Exception as exc:  # noqa: BLE001 - failures are recorded, not raised
            return StageResult(
                stage,
                "failed",
                {},
                error=str(exc),
                evidence_class=STAGE_EVIDENCE_CLASS.get(stage, "computational"),
            )
