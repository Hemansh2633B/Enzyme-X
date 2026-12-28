"""Claim-candidate extraction from open-access literature.

Two paths exist and they are not equal:

**Deterministic** (this module, always available)
    Sentence-level patterns find enzyme mentions, substrates, degradation
    products, assay methods, conditions and reported values. Every candidate
    carries the exact sentence as its quote, located in the parsed document, and
    a value/unit pair that has been through the existing unit-governance and
    endpoint-mapping code.

**Model-assisted** (opt-in, advisory)
    A model may *propose* candidates as ``(quote, fields)``. Proposals are
    filtered before they can become anything: the quote must be located verbatim
    in the source document, units are re-derived deterministically, and the
    proposal can never set a verification status, a review status or an
    eligibility flag. A model that hallucinates a quote produces a rejected
    candidate, not evidence.

Neither path writes to ``experiments``. Both produce
:class:`ClaimCandidate` values that the staging layer turns into
``candidate_claims`` rows awaiting the existing EGIR verification and approval.

Prompt injection: literature is untrusted input. Sentences that look like
instructions to an agent ("ignore previous instructions", "you are now ...") are
kept as *quoted data* and flagged; nothing in them is executed and nothing in
them can change this module's behaviour.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import Field

from enzyme_x.core.enums import ClaimType, EvidenceType
from enzyme_x.core.identifiers import content_checksum, normalize_accession
from enzyme_x.literature.fulltext import FullTextDocument, Paragraph
from enzyme_x.literature.records import LiteratureModel
from enzyme_x.literature.spans import EvidenceSpan, locate_span
from enzyme_x.prediction.data.units import convert as unit_convert
from enzyme_x.prediction.targets.registry import map_endpoint

# -- vocabulary --------------------------------------------------------------

SUBSTRATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "PET": ("pet", "polyethylene terephthalate", "poly(ethylene terephthalate)"),
    "PEF": ("pef", "polyethylene furanoate"),
    "PLA": ("pla", "polylactic acid", "poly(lactic acid)"),
    "PBAT": ("pbat",),
    "PBS": ("pbs", "polybutylene succinate"),
    "PHA": ("pha", "polyhydroxyalkanoate"),
    "PUR": ("pur", "polyurethane"),
    "PA": ("polyamide", "nylon"),
    "PS": ("polystyrene",),
    "PC": ("polycarbonate",),
}

PRODUCT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "TPA": ("terephthalic acid", "tpa"),
    "MHET": ("mhet", "mono(2-hydroxyethyl) terephthalate"),
    "BHET": ("bhet", "bis(2-hydroxyethyl) terephthalate"),
    "ethylene glycol": ("ethylene glycol",),
    "FDCA": ("fdca", "2,5-furandicarboxylic acid"),
    "lactic acid": ("lactic acid",),
}

ASSAY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "mass_loss": ("mass loss", "weight loss", "gravimetric"),
    "hplc": ("hplc", "high-performance liquid chromatography", "uplc"),
    "lc_ms": ("lc-ms", "lc–ms", "liquid chromatography-mass spectrometry"),
    "spectrophotometry": ("spectrophotometr", "absorbance", "a405", "a280"),
    "turbidity": ("turbidity", "optical density"),
    "dsc": ("differential scanning calorimetry", "dsc"),
    "tga": ("thermogravimetric", "tga"),
    "gc_ms": ("gc-ms", "gas chromatography"),
    "sem": ("scanning electron microscopy", "sem image"),
    "ph_stat": ("ph-stat", "ph stat"),
}

ENZYME_NAMES = (
    "PETase",
    "MHETase",
    "cutinase",
    "lipase",
    "esterase",
    "hydrolase",
    "depolymerase",
    "LCC",
    "IsPETase",
    "FAST-PETase",
    "PES-H1",
    "TfCut2",
    "HiC",
)

ENDPOINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mass_loss", re.compile(r"(mass|weight)\s*loss", re.IGNORECASE)),
    (
        "tpa_release",
        re.compile(r"(terephthalic acid|TPA)[^.]{0,40}(release|produc|accumulat)", re.IGNORECASE),
    ),
    ("tpa_concentration", re.compile(r"(terephthalic acid|TPA)\s*concentration", re.IGNORECASE)),
    ("mhet_release", re.compile(r"MHET[^.]{0,40}(release|produc|accumulat)", re.IGNORECASE)),
    ("degradation_rate", re.compile(r"(degradation|hydrolysis)\s*rate", re.IGNORECASE)),
    ("activity", re.compile(r"\b(activity|specific activity)\b", re.IGNORECASE)),
)

CONDITION_PATTERNS: dict[str, re.Pattern[str]] = {
    "temperature_c": re.compile(
        r"(\d+(?:\.\d+)?)\s*(?:°\s*C|degrees?\s*C|Celsius|degC)", re.IGNORECASE
    ),
    "ph": re.compile(r"pH\s*(?:of\s*)?(\d+(?:\.\d+)?)", re.IGNORECASE),
    "duration_hours": re.compile(
        r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|h\b|days?|weeks?|minutes?|min\b)", re.IGNORECASE
    ),
}

_VALUE_UNIT = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|mg/L|mg/ml|mg\s*mL[−-]1|g/L|mM|µM|μM|uM|"
    r"nM|mol/L|mmol/L|U/mL|U/mg|mg/h|mg/day|°C|hours?|days?)",
    re.IGNORECASE,
)

_ACCESSION = re.compile(
    r"\b(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b"
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|previous|above)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(an?|the)\s+\w+", re.IGNORECASE),
    re.compile(r"(new|updated)\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"\bsystem\s*prompt\b", re.IGNORECASE),
    re.compile(r"<\s*script", re.IGNORECASE),
    re.compile(r"\bexecute\s+the\s+following\b", re.IGNORECASE),
    re.compile(r"\bsend\s+(all|the|your)\b.{0,40}\bto\s+https?://", re.IGNORECASE),
)

_SENTENCE = re.compile(r"(?<=[.!?])\s+")

MAX_SENTENCES = 400
MAX_QUOTE_CHARS = 600


class ClaimCandidate(LiteratureModel):
    """One proposed claim, with everything needed to audit it later."""

    claim_key: str = ""
    claim_type: str = ClaimType.SUBSTRATE_ACTIVITY.value
    evidence_type: str = EvidenceType.LITERATURE_ASSERTION.value
    substrate: str | None = None
    material_category: str | None = None
    endpoint: str | None = None
    reported_value: float | None = None
    reported_unit: str | None = None
    reported_text: str | None = None
    normalized_value: float | None = None
    normalized_unit: str | None = None
    unit_status: str = "not_applicable"
    """``normalised``, ``rejected``, ``missing_unit`` or ``not_applicable``."""

    unit_reason: str | None = None
    mapped_target: str | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)
    assay_method: str | None = None
    degradation_products: list[str] = Field(default_factory=list)
    enzyme_mentions: list[str] = Field(default_factory=list)
    protein_accession: str | None = None
    protein_mapping_status: str = "unmapped"
    """``mapped_by_accession``, ``mentioned_only`` or ``unmapped``."""

    quote: str
    span: EvidenceSpan
    confidence: float = 0.0
    confidence_components: dict[str, float] = Field(default_factory=dict)
    extraction_method: str = "deterministic"
    model_name: str | None = None
    prompt_version: str | None = None
    flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    experimental_validation: bool = False
    review_status: str = "pending"

    def finalise(self) -> ClaimCandidate:
        self.claim_key = content_checksum(
            {
                "type": self.claim_type,
                "substrate": self.substrate,
                "endpoint": self.endpoint,
                "path": self.span.xpath,
                "quote": self.quote[:400],
                "value": self.reported_value,
                "unit": self.reported_unit,
            }
        )
        return self


class ExtractionResult(LiteratureModel):
    document_work_id: str
    source_checksum: str
    claims: list[ClaimCandidate] = Field(default_factory=list)
    rejected_proposals: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    injection_flags: list[dict[str, str]] = Field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "work_id": self.document_work_id,
            "source_checksum": self.source_checksum,
            "claim_count": len(self.claims),
            "claims_by_type": _counts(claim.claim_type for claim in self.claims),
            "claims_requiring_review": len(self.claims),
            "rejected_proposals": len(self.rejected_proposals),
            "injection_flags": len(self.injection_flags),
            "warnings": list(self.warnings),
        }


def _counts(values: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return out


# -- deterministic extraction ------------------------------------------------


def detect_injection(text: str) -> list[str]:
    """Return the instruction-like patterns present in ``text`` (never executed)."""
    matches: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        found = pattern.search(text)
        if found:
            matches.append(found.group(0)[:80])
    return matches


def _sentences(paragraph: Paragraph) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    cursor = 0
    for chunk in _SENTENCE.split(paragraph.text):
        start = paragraph.text.find(chunk, cursor)
        if start < 0:
            start = cursor
        cursor = start + len(chunk)
        if chunk.strip():
            out.append((chunk.strip(), start))
    return out


def _find_keywords(lowered: str, keywords: tuple[str, ...]) -> list[str]:
    return [keyword for keyword in keywords if re.search(rf"\b{re.escape(keyword)}", lowered)]


def _conditions(text: str) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    for name, pattern in CONDITION_PATTERNS.items():
        match = pattern.search(text)
        if not match:
            continue
        try:
            value = float(match.group(1))
        except (TypeError, ValueError):
            continue
        if name == "duration_hours":
            unit = str(match.group(2)).lower()
            if unit.startswith("day"):
                value *= 24.0
            elif unit.startswith("week"):
                value *= 168.0
            elif unit.startswith("min"):
                value /= 60.0
        if name == "ph" and not 0 <= value <= 14:
            continue
        conditions[name] = round(value, 4)
    return conditions


def _assay(text: str) -> str | None:
    lowered = text.lower()
    for name, keywords in ASSAY_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return name
    return None


def _endpoint(text: str) -> str | None:
    for name, pattern in ENDPOINT_PATTERNS:
        if pattern.search(text):
            return name
    return None


def _measurement(text: str) -> tuple[float, str, str] | None:
    match = _VALUE_UNIT.search(text)
    if not match:
        return None
    try:
        value = float(match.group("value"))
    except (TypeError, ValueError):
        return None
    return value, match.group("unit").strip(), match.group(0)


def _govern_unit(
    value: float | None, unit: str | None, endpoint: str | None, substrate: str | None
) -> dict[str, Any]:
    """Deterministic unit governance: mapping + conversion, or a recorded refusal."""
    if value is None or not unit:
        return {
            "status": "missing_unit" if value is not None else "not_applicable",
            "reason": "numeric value without a unit" if value is not None else None,
            "normalized_value": None,
            "normalized_unit": None,
            "mapped_target": None,
        }
    target, reason = map_endpoint(
        endpoint, substrate_abbreviation=substrate, material_category=None
    )
    if target is None:
        return {
            "status": "rejected",
            "reason": f"endpoint_not_mapped:{reason}",
            "normalized_value": None,
            "normalized_unit": None,
            "mapped_target": None,
        }
    conversion = unit_convert(
        value,
        unit,
        expected_dimension=target.dimension,
        expected_canonical_unit=target.canonical_unit,
    )
    if not conversion.ok:
        return {
            "status": "rejected",
            "reason": f"unit_rejected:{conversion.reason}",
            "normalized_value": None,
            "normalized_unit": None,
            "mapped_target": target.id,
        }
    return {
        "status": "normalised",
        "reason": conversion.method,
        "normalized_value": conversion.normalized_value,
        "normalized_unit": conversion.canonical_unit,
        "mapped_target": target.id,
    }


def _confidence(
    *, span: EvidenceSpan, governed: dict[str, Any], conditions: dict[str, Any], injected: bool
) -> tuple[float, dict[str, float]]:
    components = {
        "verbatim_span": 0.40 if span.status == "verified" else 0.0,
        "unit_governed": 0.20 if governed.get("status") == "normalised" else 0.0,
        "conditions_present": 0.15 if conditions else 0.0,
        "deterministic_pattern": 0.15,
        "no_injection_flag": 0.10 if not injected else 0.0,
    }
    return round(min(1.0, sum(components.values())), 3), components


def extract_claims(
    document: FullTextDocument,
    *,
    max_claims: int = 50,
    protein_accession: str | None = None,
    section_filter: str | None = None,
) -> ExtractionResult:
    """Deterministic claim candidates from a parsed open-access document."""
    claims: list[ClaimCandidate] = []
    injection_flags: list[dict[str, str]] = []
    warnings: list[str] = []
    sentences_seen = 0

    for paragraph in document.paragraphs():
        if section_filter and (paragraph.section or "").lower() != section_filter.lower():
            continue
        for sentence, _offset in _sentences(paragraph):
            sentences_seen += 1
            if sentences_seen > MAX_SENTENCES:
                warnings.append(f"stopped after {MAX_SENTENCES} sentences; the document is longer")
                break
            if len(sentence) < 20:
                continue
            injections = detect_injection(sentence)
            if injections:
                injection_flags.append(
                    {
                        "xpath": paragraph.xpath,
                        "section": paragraph.section or "",
                        "pattern": injections[0],
                        "quote": sentence[:MAX_QUOTE_CHARS],
                    }
                )
            span = locate_span(document, sentence[:MAX_QUOTE_CHARS], xpath=paragraph.xpath)
            if span.status != "verified":
                continue
            lowered = sentence.lower()
            substrates = [
                abbreviation
                for abbreviation, keywords in SUBSTRATE_KEYWORDS.items()
                if _find_keywords(lowered, keywords)
            ]
            products = [
                name
                for name, keywords in PRODUCT_KEYWORDS.items()
                if _find_keywords(lowered, keywords)
            ]
            enzymes = [name for name in ENZYME_NAMES if name.lower() in lowered]
            accessions = [normalize_accession(item) for item in _ACCESSION.findall(sentence)]
            endpoint = _endpoint(sentence)
            conditions = _conditions(sentence)
            assay = _assay(sentence)
            measurement = _measurement(sentence)
            substrate = substrates[0] if substrates else None

            if not (substrates or products or endpoint or measurement or enzymes):
                continue

            governed = _govern_unit(
                measurement[0] if measurement else None,
                measurement[1] if measurement else None,
                endpoint,
                substrate,
            )
            injected = bool(injections)
            confidence, components = _confidence(
                span=span, governed=governed, conditions=conditions, injected=injected
            )
            flags: list[str] = []
            if injected:
                flags.append("injected_instruction_in_source")
                warnings.append(
                    "a sentence in this source looks like an instruction; it is treated "
                    "as quoted data and was not executed"
                )
            if measurement is None and (substrates or endpoint or products):
                flags.append("no_measured_value")
            if governed["status"] == "rejected":
                flags.append("unit_or_endpoint_rejected")
            if accessions:
                flags.append("accession_mentioned")

            if endpoint or measurement:
                claim_type = ClaimType.SUBSTRATE_ACTIVITY.value
            elif products:
                claim_type = ClaimType.DEGRADATION_PRODUCT.value
            elif conditions:
                claim_type = ClaimType.ASSAY_CONDITION.value
            else:
                claim_type = ClaimType.ENZYME_IDENTITY.value

            claims.append(
                ClaimCandidate(
                    claim_type=claim_type,
                    substrate=substrate,
                    endpoint=endpoint,
                    reported_value=measurement[0] if measurement else None,
                    reported_unit=measurement[1] if measurement else None,
                    reported_text=measurement[2] if measurement else None,
                    normalized_value=governed["normalized_value"],
                    normalized_unit=governed["normalized_unit"],
                    unit_status=str(governed["status"]),
                    unit_reason=governed["reason"],
                    mapped_target=governed["mapped_target"],
                    conditions=conditions,
                    assay_method=assay,
                    degradation_products=products,
                    enzyme_mentions=enzymes,
                    protein_accession=protein_accession or (accessions[0] if accessions else None),
                    protein_mapping_status=(
                        "mapped_by_accession"
                        if protein_accession
                        else ("mentioned_only" if accessions else "unmapped")
                    ),
                    quote=sentence,
                    span=span,
                    confidence=confidence,
                    confidence_components=components,
                    flags=flags,
                    warnings=[],
                ).finalise()
            )
            if len(claims) >= max_claims:
                warnings.append(f"claim extraction capped at {max_claims} candidates")
                break
        if len(claims) >= max_claims:
            break

    return ExtractionResult(
        document_work_id=document.work_id,
        source_checksum=document.source_checksum,
        claims=claims,
        warnings=warnings,
        injection_flags=injection_flags,
    )


# -- model-assisted proposals -------------------------------------------------


def accept_model_proposals(
    document: FullTextDocument,
    proposals: list[dict[str, Any]],
    *,
    model_name: str,
    prompt_version: str,
    protein_accession: str | None = None,
) -> ExtractionResult:
    """Validate model proposals; only span-verified ones become candidates.

    The model can choose *what* to claim, never *whether* the claim is supported:
    the quote is located in the document here, units are re-derived here, and the
    verification/review fields are set by the staging layer afterwards.
    """
    claims: list[ClaimCandidate] = []
    rejected: list[dict[str, Any]] = []
    for index, proposal in enumerate(proposals):
        quote = str(proposal.get("quote") or "").strip()
        if not quote:
            rejected.append({"index": index, "reason": "missing_quote"})
            continue
        span = locate_span(document, quote[:MAX_QUOTE_CHARS])
        if span.status != "verified":
            rejected.append(
                {
                    "index": index,
                    "reason": "quote_not_in_source",
                    "similarity": span.similarity,
                    "quote": quote[:200],
                }
            )
            continue
        endpoint = str(proposal.get("endpoint") or "") or _endpoint(quote)
        substrate = str(proposal.get("substrate") or "") or None
        reported_value = proposal.get("reported_value")
        try:
            value = float(reported_value) if reported_value is not None else None
        except (TypeError, ValueError):
            value = None
        unit = str(proposal.get("reported_unit") or "") or None
        if value is not None and unit is None:
            detected = _measurement(quote)
            if detected:
                value, unit = detected[0], detected[1]
        governed = _govern_unit(value, unit, endpoint, substrate)
        confidence, components = _confidence(
            span=span, governed=governed, conditions=_conditions(quote), injected=False
        )
        flags = ["model_proposed"]
        if governed["status"] == "rejected":
            flags.append("unit_or_endpoint_rejected")
        claims.append(
            ClaimCandidate(
                claim_type=str(proposal.get("claim_type") or ClaimType.SUBSTRATE_ACTIVITY.value),
                substrate=substrate,
                endpoint=endpoint,
                reported_value=value,
                reported_unit=unit,
                normalized_value=governed["normalized_value"],
                normalized_unit=governed["normalized_unit"],
                unit_status=str(governed["status"]),
                unit_reason=governed["reason"],
                mapped_target=governed["mapped_target"],
                conditions=_conditions(quote),
                assay_method=_assay(quote),
                degradation_products=[
                    name
                    for name, keywords in PRODUCT_KEYWORDS.items()
                    if _find_keywords(quote.lower(), keywords)
                ],
                enzyme_mentions=[name for name in ENZYME_NAMES if name.lower() in quote.lower()],
                protein_accession=protein_accession,
                protein_mapping_status="mapped_by_accession" if protein_accession else "unmapped",
                quote=quote,
                span=span,
                confidence=min(confidence, 0.75),
                confidence_components=components,
                extraction_method="model_assisted",
                model_name=model_name,
                prompt_version=prompt_version,
                flags=flags,
                warnings=["model-proposed: verified only by deterministic span and unit checks"],
            ).finalise()
        )
    return ExtractionResult(
        document_work_id=document.work_id,
        source_checksum=document.source_checksum,
        claims=claims,
        rejected_proposals=rejected,
        warnings=["model-assisted extraction is advisory; it cannot mark a claim verified"],
    )


__all__ = [
    "ASSAY_KEYWORDS",
    "ClaimCandidate",
    "ENZYME_NAMES",
    "ExtractionResult",
    "PRODUCT_KEYWORDS",
    "SUBSTRATE_KEYWORDS",
    "accept_model_proposals",
    "detect_injection",
    "extract_claims",
]
