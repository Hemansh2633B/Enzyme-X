"""Deterministic (rule-based) evidence extraction.

Rules are intentionally conservative:

* PAZy protein–substrate associations are **curated database associations**
  (``EvidenceType.CURATED``), never presented as directly retrieved
  experiments. ``oligomer_only`` associations become oligomer-activity
  claims and are never upgraded to polymer-degradation claims.
* PAZy assay measurements are structured experimental reports, so their
  claims are ``EXPERIMENTAL`` — but still extraction-method
  ``deterministic`` and review-status ``pending`` until a human accepts
  them.
* Publication abstract/full-text mentions are **literature assertions**
  (``EvidenceType.LITERATURE_ASSERTION``) with
  ``experimental_validation=False``: an abstract alone never establishes a
  measured property. Degradation products, substrates, and numeric
  conditions (temperature, pH) are located with explicit patterns, and the
  exact supporting text is retained.
"""

from __future__ import annotations

import re
from typing import Any

from enzyme_x.core.enums import (
    ClaimType,
    EvidenceType,
    ExtractionMethod,
    TransformationVersion,
)
from enzyme_x.core.schemas import (
    ExperimentRecord,
    ProteinRecord,
    PublicationRecord,
    SourceLocation,
)
from enzyme_x.extraction.base import EvidenceExtractor
from enzyme_x.extraction.schemas import ExtractedClaim
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

_SUBSTRATE_KEYWORDS: dict[str, list[str]] = {
    "PET": ["pet", "polyethylene terephthalate", "poly(ethylene terephthalate)"],
    "PEF": ["pef", "polyethylene furanoate"],
    "PLA": ["pla", "polylactic acid", "poly(lactic acid)"],
    "PBAT": ["pbat"],
    "PBS": ["pbs", "polybutylene succinate"],
    "PHA": ["pha", "polyhydroxyalkanoate"],
    "PUR": ["pur", "polyurethane"],
    "PE": ["polyethylene"],
    "PP": ["polypropylene"],
    "PS": ["polystyrene"],
    "PC": ["polycarbonate"],
    "PA": ["polyamide", "nylon"],
    "PVC": ["pvc", "polyvinyl chloride"],
}

_PRODUCT_KEYWORDS: dict[str, list[str]] = {
    "TPA": ["terephthalic acid", "tpa"],
    "MHET": ["mhet", "mono(2-hydroxyethyl) terephthalate"],
    "BHET": ["bhet", "bis(2-hydroxyethyl) terephthalate"],
    "ethylene glycol": ["ethylene glycol", "ethane-1,2-diol"],
    "FDCA": ["fdca", "2,5-furandicarboxylic acid"],
    "lactic acid": ["lactic acid"],
    "6-hydroxyhexanoic acid": ["6-hydroxyhexanoic acid"],
    "adipic acid": ["adipic acid"],
}

_TEMP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:°\s*C|degrees?\s*C|°C|Celsius)", re.IGNORECASE)
_PH_RE = re.compile(r"pH\s*(?:of\s*)?(\d+(?:\.\d+)?)", re.IGNORECASE)
_ACTIVITY_RE = re.compile(
    r"(activity|degrad\w*|hydroly\w*|depolymer\w*|mass loss)\b", re.IGNORECASE
)


def _find_keywords(text_lower: str, keywords: list[str]) -> list[str]:
    found: list[str] = []
    for kw in keywords:
        if re.search(rf"\b{re.escape(kw)}\b", text_lower):
            found.append(kw)
    return found


def _sentence_around(text: str, start: int, window: int = 240) -> str:
    lo = max(0, start - window // 2)
    hi = min(len(text), start + window // 2)
    snippet = text[lo:hi].strip()
    return snippet


class DeterministicExtractor(EvidenceExtractor):
    """Conservative rule-based extractor. No network, no model."""

    method_name = ExtractionMethod.DETERMINISTIC.value

    # -- proteins -----------------------------------------------------------
    def extract_from_protein(self, protein: ProteinRecord) -> list[ExtractedClaim]:
        claims: list[ExtractedClaim] = []
        for assoc in protein.substrates or []:
            substrate_name = assoc.substrate.abbreviation or assoc.substrate.name
            is_oligomer = bool(assoc.oligomer_only)
            claim_type = (
                ClaimType.OLIGOMER_ACTIVITY.value
                if is_oligomer
                else ClaimType.SUBSTRATE_ACTIVITY.value
            )
            content = {
                "assertion": (
                    f"{protein.name or protein.source_id} is associated with substrate "
                    f"{substrate_name}"
                    + (" (oligomer-only evidence)" if is_oligomer else "")
                    + (" and is verified in PAZy" if assoc.verified else "")
                ),
                "oligomer_only": assoc.oligomer_only,
                "verified": assoc.verified,
                "substrate_name": assoc.substrate.name,
            }
            claims.append(
                ExtractedClaim(
                    protein_source_id=protein.source_id,
                    protein_uniprot_accession=protein.uniprot_accession,
                    publication_doi=(
                        assoc.supporting_publication_dois[0]
                        if assoc.supporting_publication_dois
                        else None
                    ),
                    claim_type=claim_type,
                    substrate=substrate_name,
                    evidence_type=EvidenceType.CURATED.value,
                    content=content,
                    source_location=SourceLocation(locator="PAZy protein record substrates[]"),
                    extraction_method=self.method_name,
                    review_status="pending",
                    experimental_validation=False,
                    source_database=protein.source,
                    source_record_id=protein.source_id,
                    source_url=protein.source_url,
                )
            )
        if protein.organism and protein.organism.scientific_name:
            claims.append(
                ExtractedClaim(
                    protein_source_id=protein.source_id,
                    protein_uniprot_accession=protein.uniprot_accession,
                    claim_type=ClaimType.ORGANISM.value,
                    evidence_type=EvidenceType.CURATED.value,
                    content={
                        "assertion": f"Protein organism is {protein.organism.scientific_name}",
                        "scientific_name": protein.organism.scientific_name,
                        "ncbi_taxonomy_id": protein.organism.ncbi_taxonomy_id,
                    },
                    extraction_method=self.method_name,
                    review_status="pending",
                    experimental_validation=False,
                    source_database=protein.source,
                    source_record_id=protein.source_id,
                    source_url=protein.source_url,
                )
            )
        return claims

    # -- experiments ----------------------------------------------------------
    def extract_from_experiment(self, experiment: ExperimentRecord) -> list[ExtractedClaim]:
        substrate = (
            experiment.substrate_abbreviation
            or experiment.material_name
            or experiment.substrate_name
        )
        content = {
            "assertion": (
                f"Reported {experiment.endpoint} = {experiment.value} {experiment.unit} "
                f"for substrate {substrate}"
            ).strip(),
            "endpoint": experiment.endpoint,
            "value": experiment.value,
            "unit": experiment.unit,
            "material_category": experiment.material_category.value,
            "temperature_c": experiment.temperature_c,
            "ph": experiment.ph,
            "assay_method": experiment.assay_method,
        }
        return [
            ExtractedClaim(
                protein_source_id=experiment.protein_source_id,
                protein_uniprot_accession=experiment.protein_uniprot_accession,
                publication_doi=experiment.publication_doi,
                claim_type=ClaimType.SUBSTRATE_ACTIVITY.value,
                substrate=substrate,
                evidence_type=EvidenceType.EXPERIMENTAL.value,
                content=content,
                source_location=experiment.source_location,
                extraction_method=self.method_name,
                review_status="pending",
                experimental_validation=True,
                source_database=experiment.source,
                source_record_id=experiment.source_record_id,
            )
        ]

    # -- publications / free text --------------------------------------------
    def extract_from_publication(
        self,
        publication: PublicationRecord,
        *,
        protein: ProteinRecord | None = None,
    ) -> list[ExtractedClaim]:
        text = publication.abstract or publication.title or ""
        if publication.raw_payload and isinstance(publication.raw_payload, dict):
            # Some Europe PMC core results carry full text in the payload.
            full = publication.raw_payload.get("fullText") or ""
            if full:
                text = f"{text}\n{full}"
        claims = self.extract_text(
            text,
            context={
                "publication_doi": publication.doi,
                "publication_pmid": publication.pmid,
                "publication_pmcid": publication.pmcid,
                "source_database": publication.source,
                "source_record_id": publication.source_id,
                "source_url": publication.source_url,
                "protein_source_id": protein.source_id if protein else None,
                "protein_uniprot_accession": protein.uniprot_accession if protein else None,
            },
        )
        # Title/abstract-only evidence stays a literature assertion.
        for claim in claims:
            claim.evidence_type = EvidenceType.LITERATURE_ASSERTION.value
            claim.experimental_validation = False
            claim.review_status = "pending"
            claim.extraction_method = self.method_name
        return claims

    def extract_text(
        self, text: str, *, context: dict[str, Any] | None = None
    ) -> list[ExtractedClaim]:
        ctx = context or {}
        if not text:
            return []
        lower = text.lower()
        claims: list[ExtractedClaim] = []

        def _base(**overrides):  # type: ignore[no-untyped-def]
            values = {
                "protein_source_id": ctx.get("protein_source_id"),
                "protein_uniprot_accession": ctx.get("protein_uniprot_accession"),
                "publication_doi": ctx.get("publication_doi"),
                "extraction_method": self.method_name,
                "review_status": "pending",
                "experimental_validation": False,
                "source_database": ctx.get("source_database", "unknown"),
                "source_record_id": ctx.get("source_record_id"),
                "source_url": ctx.get("source_url"),
                "source_location": SourceLocation(locator="abstract_or_full_text"),
            }
            values.update(overrides)
            return values

        substrates_found: list[str] = []
        for abbreviation, keywords in _SUBSTRATE_KEYWORDS.items():
            hits = _find_keywords(lower, keywords)
            if hits:
                substrates_found.append(abbreviation)
                match = re.search(rf"\b{re.escape(hits[0])}\b", lower)
                snippet = _sentence_around(text, match.start()) if match else ""
                has_activity = bool(_ACTIVITY_RE.search(snippet)) if snippet else False
                claims.append(
                    ExtractedClaim(
                        **_base(
                            claim_type=ClaimType.SUBSTRATE_ACTIVITY.value,
                            substrate=abbreviation,
                            evidence_type=EvidenceType.LITERATURE_ASSERTION.value,
                            content={
                                "assertion": (
                                    f"Publication mentions substrate {abbreviation}"
                                    + (
                                        " in an activity/degradation context"
                                        if has_activity
                                        else ""
                                    )
                                ),
                                "matched_terms": hits,
                                "activity_context": has_activity,
                            },
                            extracted_text=snippet or None,
                        )
                    )
                )

        for product, keywords in _PRODUCT_KEYWORDS.items():
            hits = _find_keywords(lower, keywords)
            if hits:
                match = re.search(rf"\b{re.escape(hits[0])}\b", lower)
                snippet = _sentence_around(text, match.start()) if match else ""
                claims.append(
                    ExtractedClaim(
                        **_base(
                            claim_type=ClaimType.DEGRADATION_PRODUCT.value,
                            substrate=substrates_found[0] if substrates_found else None,
                            evidence_type=EvidenceType.LITERATURE_ASSERTION.value,
                            content={
                                "assertion": f"Publication mentions degradation product {product}",
                                "product": product,
                                "matched_terms": hits,
                            },
                            extracted_text=snippet or None,
                        )
                    )
                )

        temp_match = _TEMP_RE.search(text)
        if temp_match:
            try:
                value = float(temp_match.group(1))
            except ValueError:
                value = None
            if value is not None:
                claims.append(
                    ExtractedClaim(
                        **_base(
                            claim_type=ClaimType.ASSAY_CONDITION.value,
                            substring=None,
                            evidence_type=EvidenceType.LITERATURE_ASSERTION.value,
                            content={
                                "assertion": f"Reported temperature {value} °C",
                                "temperature_c": value,
                            },
                            extracted_text=_sentence_around(text, temp_match.start()),
                        )
                    )
                )

        ph_match = _PH_RE.search(text)
        if ph_match:
            try:
                value = float(ph_match.group(1))
            except ValueError:
                value = None
            if value is not None and 0 <= value <= 14:
                claims.append(
                    ExtractedClaim(
                        **_base(
                            claim_type=ClaimType.ASSAY_CONDITION.value,
                            evidence_type=EvidenceType.LITERATURE_ASSERTION.value,
                            content={
                                "assertion": f"Reported pH {value}",
                                "ph": value,
                            },
                            extracted_text=_sentence_around(text, ph_match.start()),
                        )
                    )
                )
        return claims

    # Convenience used by the research coordinator.
    def transformation_version(self) -> str:
        return TransformationVersion.DETERMINISTIC_EVIDENCE.value
