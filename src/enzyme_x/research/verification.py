"""Claim verification + critic + data-quality audit (Phase 4 §9/§13).

Deterministic trust pipeline. An LLM may add advisory flags, but status
and eligibility decisions here never depend on model agreement:

    extracted candidate
      → critic flags (unsupported, units, polymer/oligomer, conditions…)
      → verification checks (pub, identity, substrate, endpoint, unit,
        duplicates, contradictions) → claim status + evidence category
      → auditor eligibility (experiment vs evidence-claim vs neither)
      → human/policy review (governance) before anything trusted changes
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.enums import CandidateClaimStatus, EvidenceCategory
from enzyme_x.database.models import Experiment, Protein, Publication
from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.prediction.data.units import convert as unit_convert
from enzyme_x.prediction.targets.registry import map_endpoint

_SUBSTRATE_ABBREVIATIONS = ("PET", "PLA", "PBAT", "PBS", "PHA", "PUR", "PE", "PP")


def _check(name: str, ok: bool, detail: str = "", severity: str = "medium") -> dict[str, Any]:
    return {
        "name": name,
        "status": "pass" if ok else "fail",
        "detail": detail,
        "severity": severity,
    }


def _resolve_substrate(session: Session, claim: Any) -> Any | None:
    from enzyme_x.database.models import Substrate

    if getattr(claim, "substrate_id", None):
        row = session.get(Substrate, claim.substrate_id)
        if row is not None:
            return row
    name = str(getattr(claim, "substrate_name", None) or "").strip()
    if not name:
        return None
    rows = session.query(Substrate).all()
    for row in rows:
        if name.lower() in {str(row.name or "").lower(), str(row.abbreviation or "").lower()}:
            return row
    upper = name.upper()
    for abbr in _SUBSTRATE_ABBREVIATIONS:
        if abbr in upper.split() or upper.startswith(f"{abbr} ") or upper == abbr:
            for row in rows:
                if str(row.abbreviation or "").upper() == abbr:
                    return row
            return None
    return None


def critique_claim(claim: Any) -> list[dict[str, Any]]:
    """Scientific Critic (deterministic rules). Returns advisory flags."""
    flags: list[dict[str, Any]] = []

    def flag(category: str, severity: str, message: str) -> None:
        flags.append({"category": category, "severity": severity, "message": message})

    extracted = str(getattr(claim, "extracted_text", None) or "")
    if len(extracted.strip()) < 10:
        flag("unsupported_statement", "high", "Claim lacks verbatim supporting source text.")
    if not getattr(claim, "publication_id", None):
        flag("missing_citation", "high", "Claim has no linked publication.")
    value = getattr(claim, "value", None)
    unit = getattr(claim, "unit", None)
    if value is not None and not unit:
        flag("incompatible_units", "high", "Numeric measurement without a unit.")
    conditions = getattr(claim, "conditions", None) or {}
    present = [
        k
        for k in ("temperature_c", "ph", "duration_hours", "duration_value")
        if conditions.get(k) is not None
    ]
    if value is not None and not present:
        flag(
            "missing_assay_conditions", "medium", "Measurement reports no temperature/pH/duration."
        )
    material = str(getattr(claim, "material_category", None) or "").lower()
    if material == "oligomer" and getattr(claim, "value", None) is not None:
        flag(
            "polymer_oligomer_confusion_risk",
            "high",
            "Numeric claim on oligomer material must not be treated as polymer degradation.",
        )
    evidence_type = str(getattr(claim, "evidence_type", "") or "").lower()
    if evidence_type == "computational" and value is not None:
        flag(
            "computational_presented_as_measurement",
            "high",
            "Computational-evidence claim carries a numeric measurement value.",
        )
    if not getattr(claim, "protein_id", None):
        flag(
            "unresolved_protein_identity",
            "medium",
            "Protein identity not resolved to a stored record.",
        )
    return flags


def _contradictions_for(session: Session, claim: CandidateClaim) -> list[dict[str, Any]]:
    """Trusted experiments + sibling candidates with materially different values."""
    found: list[dict[str, Any]] = []
    if claim.value is None or not claim.protein_id or not claim.endpoint:
        return found
    experiments = (
        session.query(Experiment)
        .filter(Experiment.protein_id == claim.protein_id, Experiment.endpoint == claim.endpoint)
        .all()
    )
    for exp in experiments:
        if exp.id == claim.applied_experiment_id or exp.value is None:
            continue
        if _values_conflict(float(claim.value), float(exp.value)):
            found.append(
                {
                    "source": "experiment",
                    "id": exp.id,
                    "value": exp.value,
                    "unit": exp.unit,
                    "publication_id": exp.publication_id,
                }
            )
    siblings = (
        session.query(CandidateClaim)
        .filter(
            CandidateClaim.protein_id == claim.protein_id,
            CandidateClaim.endpoint == claim.endpoint,
            CandidateClaim.id != claim.id,
        )
        .all()
    )
    for sibling in siblings:
        if sibling.value is None:
            continue
        if _values_conflict(float(claim.value), float(sibling.value)):
            found.append(
                {
                    "source": "candidate_claim",
                    "id": sibling.id,
                    "value": sibling.value,
                    "unit": sibling.unit,
                    "publication_id": sibling.publication_id,
                    "status": sibling.status,
                }
            )
    return found


def _values_conflict(a: float, b: float, *, rel_threshold: float = 0.5) -> bool:
    if a == b:
        return False
    scale = max(abs(a), abs(b))
    if scale == 0:
        return False
    return abs(a - b) / scale > rel_threshold


def _duplicate_of_experiment(session: Session, claim: CandidateClaim) -> str | None:
    if claim.value is None or not claim.protein_id:
        return None
    rows = (
        session.query(Experiment)
        .filter(
            Experiment.protein_id == claim.protein_id,
            Experiment.endpoint == claim.endpoint,
            Experiment.value == claim.value,
            Experiment.unit == claim.unit,
            Experiment.publication_id == claim.publication_id,
        )
        .all()
    )
    return rows[0].id if rows else None


def verify_claim(session: Session, claim: CandidateClaim) -> dict[str, Any]:
    """Run all verification checks; mutate+return status/category summary."""
    checks: list[dict[str, Any]] = []
    flags = critique_claim(claim)

    publication = session.get(Publication, claim.publication_id) if claim.publication_id else None
    checks.append(
        _check(
            "publication_reference",
            publication is not None,
            f"publication_id={claim.publication_id}",
            "high",
        )
    )
    protein = session.get(Protein, claim.protein_id) if claim.protein_id else None
    checks.append(
        _check("protein_identity", protein is not None, f"protein_id={claim.protein_id}", "high")
    )
    checks.append(
        _check(
            "source_text_present",
            len(str(claim.extracted_text or "").strip()) >= 10,
            "extracted_text length",
        )
    )
    substrate = _resolve_substrate(session, claim)
    if substrate is not None and not claim.substrate_id:
        claim.substrate_id = substrate.id
    checks.append(
        _check(
            "substrate_resolved",
            substrate is not None or claim.value is None,
            f"substrate={claim.substrate_name}",
            "medium",
        )
    )

    target = None
    target_reason = ""
    unit_ok = True
    if claim.value is not None:
        target, target_reason = map_endpoint(
            claim.endpoint,
            substrate_abbreviation=substrate.abbreviation if substrate else None,
            material_category=claim.material_category,
        )
        checks.append(
            _check(
                "endpoint_mapped",
                target is not None,
                target.id if target else target_reason,
                "high",
            )
        )
        if target is not None:
            conversion = unit_convert(
                float(claim.value),
                claim.unit,
                expected_dimension=target.dimension,
                expected_canonical_unit=target.canonical_unit,
            )
            unit_ok = conversion.ok
            checks.append(
                _check(
                    "unit_compatible",
                    conversion.ok,
                    conversion.reason or conversion.method,
                    "high",
                )
            )
        else:
            unit_ok = False
            checks.append(
                _check("unit_compatible", False, f"unmapped endpoint: {target_reason}", "high")
            )

    duplicate_id = _duplicate_of_experiment(session, claim)
    checks.append(
        _check("not_duplicate_of_experiment", duplicate_id is None, duplicate_id or "", "medium")
    )
    contradictions = _contradictions_for(session, claim)
    checks.append(
        _check(
            "no_contradiction",
            not contradictions,
            f"{len(contradictions)} conflicting record(s)",
            "medium",
        )
    )

    hard_failures = [c for c in checks if c["status"] == "fail" and c["severity"] == "high"]
    if publication is None or protein is None or len(str(claim.extracted_text or "").strip()) < 10:
        status = CandidateClaimStatus.INSUFFICIENT_INFORMATION.value
    elif claim.value is not None and not unit_ok:
        status = CandidateClaimStatus.REJECTED.value
    elif contradictions:
        status = CandidateClaimStatus.CONTRADICTORY.value
    elif hard_failures:
        status = CandidateClaimStatus.INSUFFICIENT_INFORMATION.value
    else:
        status = CandidateClaimStatus.VERIFIED.value

    if (
        claim.evidence_type == "experimental"
        and claim.value is not None
        and publication is not None
    ):
        category = EvidenceCategory.DIRECT_MEASUREMENT.value
    elif publication is not None and len(str(claim.extracted_text or "").strip()) >= 10:
        category = EvidenceCategory.PRIMARY_EXPERIMENTAL.value
    elif claim.evidence_type == "computational":
        category = EvidenceCategory.COMPUTATIONAL_PREDICTION.value
    elif claim.evidence_type in {"curated", "database"}:
        category = EvidenceCategory.CURATED_DATABASE.value
    elif publication is not None:
        category = EvidenceCategory.SECONDARY_LITERATURE.value
    else:
        category = EvidenceCategory.UNKNOWN.value

    claim.status = status
    claim.evidence_category = category
    claim.verification = {
        "checks": checks,
        "critic_flags": flags,
        "contradictions": contradictions,
        "duplicate_of_experiment_id": duplicate_id,
        "mapped_target": target.id if target else None,
        "verified_by": "deterministic_verification_pipeline",
    }
    # Mirror contradiction status onto sibling candidates when both are unverified.
    if contradictions:
        for item in contradictions:
            if item["source"] == "candidate_claim":
                sibling = session.get(CandidateClaim, item["id"])
                if sibling is not None and sibling.status in {
                    CandidateClaimStatus.VERIFIED.value,
                    CandidateClaimStatus.PENDING_VERIFICATION.value,
                    CandidateClaimStatus.DISCOVERED.value,
                }:
                    sibling.status = CandidateClaimStatus.CONTRADICTORY.value
                    verification = dict(sibling.verification or {})
                    verification.setdefault("contradictions", []).append(
                        {
                            "source": "candidate_claim",
                            "id": claim.id,
                            "value": claim.value,
                            "unit": claim.unit,
                        }
                    )
                    sibling.verification = verification
    session.flush()
    return claim.verification


def audit_eligibility(session: Session, claim: CandidateClaim) -> dict[str, Any]:
    """Data Quality Auditor: experiment / evidence-claim eligibility."""
    reasons: list[str] = []
    protein = session.get(Protein, claim.protein_id) if claim.protein_id else None
    experiment_eligible = True
    if claim.status != CandidateClaimStatus.VERIFIED.value:
        experiment_eligible = False
        reasons.append(f"claim_status_{claim.status}")
    if claim.value is None:
        experiment_eligible = False
        reasons.append("non_numeric_claim_cannot_become_experiment")
    if protein is None or not protein.sequence:
        experiment_eligible = False
        reasons.append("protein_missing_sequence")
    verification = claim.verification or {}
    if verification.get("duplicate_of_experiment_id"):
        experiment_eligible = False
        reasons.append("duplicate_of_existing_experiment")
    if not verification.get("mapped_target"):
        experiment_eligible = False
        reasons.append("endpoint_not_mapped_to_registered_target")
    evidence_eligible = claim.status == CandidateClaimStatus.VERIFIED.value
    if not evidence_eligible:
        reasons.append(f"not_verified_for_evidence_claim:{claim.status}")
    conditions = claim.conditions or {}
    completeness = sum(
        1
        for key in ("temperature_c", "ph", "duration_hours", "duration_value")
        if conditions.get(key) is not None
    )
    claim.eligibility = {
        "eligible_for_experiment": bool(experiment_eligible),
        "eligible_for_evidence_claim": bool(evidence_eligible),
        "reasons": reasons,
        "condition_completeness": completeness,
        "review_required": True,
        "audited_by": "deterministic_data_quality_auditor",
    }
    session.flush()
    return claim.eligibility


def verify_and_audit(session: Session, claim: CandidateClaim) -> dict[str, Any]:
    verification = verify_claim(session, claim)
    eligibility = audit_eligibility(session, claim)
    return {"verification": verification, "eligibility": eligibility}
