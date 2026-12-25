"""Hypothesis management (Phase 4 §10).

Hypotheses are explicitly *not* discoveries. Wording is constrained to
dataset-relative claims ("potential research gap identified in the
currently indexed dataset") and statuses move only on deterministic
evidence rules — never on model confidence.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import HypothesisStatus, KnowledgeGapCategory
from enzyme_x.database.research_models import CandidateClaim, ResearchHypothesis

_FORBIDDEN_PHRASES = (
    "no one has ever",
    "first ever",
    "never been investigated",
    "unprecedented",
)


def sanitize_statement(text: str) -> str:
    cleaned = text
    for phrase in _FORBIDDEN_PHRASES:
        if phrase in cleaned.lower():
            cleaned = re.sub(
                re.escape(phrase), "in the currently indexed dataset", cleaned, flags=re.I
            )
    return cleaned


def _statement_key(statement: str) -> str:
    return hashlib.sha256(statement.strip().lower().encode("utf-8")).hexdigest()[:16]


def propose_hypotheses(
    session: Session,
    session_id: str,
    *,
    gaps: list[Any] | None = None,
    contradictions: list[Any] | None = None,
    predictor_findings: list[dict[str, Any]] | None = None,
    limit: int = 5,
) -> list[ResearchHypothesis]:
    """Deterministically propose hypotheses from gaps/contradictions/errors."""
    proposals: list[dict[str, Any]] = []
    for gap in gaps or []:
        category = getattr(gap, "category", None)
        target = getattr(gap, "related_target", None)
        if category == KnowledgeGapCategory.MACHINE_LEARNING.value and target:
            proposals.append(
                {
                    "statement": (
                        f"Additional independent experimental measurements for `{target}` "
                        "may improve grouped-validation performance beyond the currently "
                        "indexed dataset coverage."
                    ),
                    "rationale": f"Linked to ML gap {getattr(gap, 'gap_key', '?')}.",
                    "supporting_evidence": [
                        {
                            "gap_id": getattr(gap, "id", None),
                            "gap_key": getattr(gap, "gap_key", None),
                        }
                    ],
                    "assumptions": [
                        "Accessible primary literature contains further eligible measurements."
                    ],
                    "protein_ids": list(getattr(gap, "related_protein_ids", []) or []),
                    "substrates": ["PET"],
                    "measurable_outcome": (
                        f"Eligible observations/proteins/clusters for {target} increase "
                        "in the next dataset version without eligibility-gate regression."
                    ),
                    "confidence": "low",
                }
            )
        elif category == KnowledgeGapCategory.EXPERIMENTAL_DATA.value:
            proposals.append(
                {
                    "statement": (
                        "Condition-complete experimental records for the proteins in "
                        "this gap may reduce unexplained cross-study variation in "
                        "reported degradation measurements."
                    ),
                    "rationale": f"Linked to experimental-data gap {getattr(gap, 'gap_key', '?')}.",
                    "supporting_evidence": [
                        {
                            "gap_id": getattr(gap, "id", None),
                            "gap_key": getattr(gap, "gap_key", None),
                        }
                    ],
                    "assumptions": [
                        "Original publications document conditions that extraction missed."
                    ],
                    "protein_ids": list(getattr(gap, "related_protein_ids", []) or []),
                    "substrates": ["PET"],
                    "measurable_outcome": (
                        "Condition completeness of eligible records increases on rebuild."
                    ),
                    "confidence": "low",
                }
            )
    for claim in contradictions or []:
        proposals.append(
            {
                "statement": (
                    f"Reported `{getattr(claim, 'endpoint', 'endpoint')}` differences for the "
                    "same protein may be explained by assay-condition or substrate-preparation "
                    "differences rather than enzyme identity alone."
                ),
                "rationale": "Contradictory candidate claims were identified during verification.",
                "supporting_evidence": [
                    {
                        "claim_id": claim.id,
                        "contradicts": (claim.verification or {}).get("contradictions", []),
                    }
                ],
                "assumptions": [
                    "Conditions differ between the conflicting reports but are retrievable."
                ],
                "protein_ids": [claim.protein_id] if claim.protein_id else [],
                "substrates": [claim.substrate_name] if claim.substrate_name else [],
                "measurable_outcome": (
                    "Condition-complete records for both reports allow residual comparison."
                ),
                "confidence": "low",
            }
        )
    for finding in predictor_findings or []:
        proposals.append(
            {
                "statement": (
                    "Predictions in the weakly supported region identified by the "
                    "predictive analyst may improve with condition-complete training "
                    "records from under-represented clusters."
                ),
                "rationale": str(finding.get("message") or "Predictor finding."),
                "supporting_evidence": [finding],
                "assumptions": ["Weakness reflects coverage, not irreducible assay noise."],
                "protein_ids": list(finding.get("related_ids") or []),
                "substrates": ["PET"],
                "measurable_outcome": (
                    "Per-cluster OOF error for the weak region decreases on "
                    "identical evaluation grouping."
                ),
                "confidence": "low",
            }
        )

    created: list[ResearchHypothesis] = []
    existing_statements = {
        _statement_key(h.statement)
        for h in session.query(ResearchHypothesis)
        .filter(ResearchHypothesis.session_id == session_id)
        .all()
        if h.status != HypothesisStatus.ARCHIVED.value
    }
    for proposal in proposals:
        if len(created) >= limit:
            break
        statement = sanitize_statement(proposal["statement"])
        key = _statement_key(statement)
        if key in existing_statements:
            continue
        row = ResearchHypothesis(
            session_id=session_id,
            statement=statement,
            rationale=proposal["rationale"],
            supporting_evidence=proposal.get("supporting_evidence") or [],
            contradictory_evidence=[],
            assumptions=proposal.get("assumptions") or [],
            protein_ids=proposal.get("protein_ids") or [],
            substrates=proposal.get("substrates") or [],
            measurable_outcome=proposal.get("measurable_outcome") or "",
            confidence=proposal.get("confidence") or "low",
            status=HypothesisStatus.PROPOSED.value,
            source_refs=proposal.get("supporting_evidence") or [],
        )
        session.add(row)
        created.append(row)
        existing_statements.add(key)
    session.commit()
    for row in created:
        session.refresh(row)
    return created


def refresh_hypothesis_statuses(session: Session, session_id: str) -> int:
    """Deterministic status updates from verified/contradictory claims."""
    updated = 0
    hypotheses = (
        session.query(ResearchHypothesis).filter(ResearchHypothesis.session_id == session_id).all()
    )
    for hypothesis in hypotheses:
        if hypothesis.status == HypothesisStatus.ARCHIVED.value:
            continue
        supporting = hypothesis.supporting_evidence or []
        claim_ids = [
            ref.get("claim_id")
            for ref in supporting
            if isinstance(ref, dict) and ref.get("claim_id")
        ]
        if not claim_ids:
            continue
        claims = session.query(CandidateClaim).filter(CandidateClaim.id.in_(claim_ids)).all()
        verified = [c for c in claims if c.status == "verified"]
        contradicted = [c for c in claims if c.status == "contradictory"]
        if contradicted and not verified:
            hypothesis.status = HypothesisStatus.CONTRADICTED.value
            updated += 1
        elif verified and not contradicted:
            hypothesis.status = HypothesisStatus.SUPPORTED_BY_EXISTING_EVIDENCE.value
            updated += 1
        elif verified and contradicted:
            hypothesis.status = HypothesisStatus.INCONCLUSIVE.value
            updated += 1
    session.commit()
    return updated
