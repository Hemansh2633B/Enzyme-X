"""Explainable protein dossier.

The dossier answers, for one protein record, "what do we actually know, how do we
know it, and what is missing?" — without inventing anything. Each section carries a
:class:`ClaimClass` label, a citation list and, where an inference was made, the
named thresholds behind it. Every hole is reported as an explicit
:class:`EvidenceGap` with a resolution hint instead of being silently omitted or
filled with a plausible-looking value.

Contradictions (an accession/sequence mismatch, two incompatible substrate forms,
a predicted structure recorded as experimental) are surfaced separately, because a
reviewer needs to see them even when the rest of the dossier is sound.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.protein_intelligence.operations.artifacts import utcnow_iso
from enzyme_x.protein_intelligence.operations.external import (
    analyse_secondary_structure,
    analyse_solvent_accessibility,
    annotate_protein_families,
    annotate_protein_interpro,
    search_sequence_homologues,
)
from enzyme_x.protein_intelligence.operations.semantics import (
    CLAIM_LABELS,
    ClaimClass,
    SimilarityThresholds,
    compare_sequences,
    material_claim_note,
    structure_claim_class,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
    validate_sequence,
)

DOSSIER_VERSION = "1.0.0"
_ACCESSION_RE = re.compile(
    r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$"
)


class EvidenceGap(NormalizedModel):
    """Something the dossier could not establish, and how to close it."""

    code: str
    section: str
    message: str
    resolution_hint: str = ""
    blocks_claim: bool = False


class Contradiction(NormalizedModel):
    """Two recorded statements that cannot both be true."""

    code: str
    section: str
    message: str
    severity: str = "warning"
    records: list[str] = Field(default_factory=list)


class CitationEntry(NormalizedModel):
    """One citable source behind a dossier section."""

    kind: str
    identifier: str
    label: str
    used_for: list[str] = Field(default_factory=list)
    url: str | None = None


class SectionClaim(NormalizedModel):
    """A dossier section with its claim class and the caveats that limit it."""

    name: str
    claim_class: ClaimClass
    label: str
    limitations: list[str] = Field(default_factory=list)
    content: dict[str, Any] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)


class ProteinDossier(NormalizedModel):
    """Evidence-grounded view of one protein, with gaps and contradictions."""

    dossier_version: str = DOSSIER_VERSION
    identifier: str
    protein_id: str
    name: str | None = None
    uniprot_accession: str | None = None
    sequence_length: int | None = None
    sequence_sha256: str | None = None
    status: str = "partial"
    sections: list[SectionClaim] = Field(default_factory=list)
    gaps: list[EvidenceGap] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    citations: list[CitationEntry] = Field(default_factory=list)
    thresholds: SimilarityThresholds = Field(default_factory=SimilarityThresholds)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    classification_labels: dict[str, str] = Field(default_factory=lambda: dict(CLAIM_LABELS))
    statement: str = (
        "This dossier reports stored records, database annotations, sequence- and "
        "structure-derived values and (where present) model predictions. It makes no "
        "functional claim that is not backed by a measured assay on a defined substrate."
    )
    generated_at: str = Field(default_factory=utcnow_iso)

    def section(self, name: str) -> SectionClaim | None:
        return next((item for item in self.sections if item.name == name), None)

    def gap_codes(self) -> list[str]:
        return [gap.code for gap in self.gaps]

    def to_payload(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifacts"] = list(payload.get("artifacts") or [])
        payload["source_ids"] = sorted(
            {entry.identifier for entry in self.citations if entry.identifier}
        )
        payload["warnings"] = [gap.message for gap in self.gaps]
        return payload


class _GapCollector:
    def __init__(self) -> None:
        self.gaps: list[EvidenceGap] = []
        self.contradictions: list[Contradiction] = []
        self.citations: list[CitationEntry] = []
        self.artifacts: list[dict[str, Any]] = []

    def gap(
        self,
        code: str,
        section: str,
        message: str,
        *,
        hint: str = "",
        blocks_claim: bool = False,
    ) -> None:
        self.gaps.append(
            EvidenceGap(
                code=code,
                section=section,
                message=message,
                resolution_hint=hint,
                blocks_claim=blocks_claim,
            )
        )

    def contradict(
        self,
        code: str,
        section: str,
        message: str,
        *,
        severity: str = "warning",
        records: Sequence[str] | None = None,
    ) -> None:
        self.contradictions.append(
            Contradiction(
                code=code,
                section=section,
                message=message,
                severity=severity,
                records=list(records or []),
            )
        )

    def cite(
        self,
        *,
        kind: str,
        identifier: str,
        label: str,
        used_for: Sequence[str],
        url: str | None = None,
    ) -> None:
        self.citations.append(
            CitationEntry(
                kind=kind,
                identifier=identifier,
                label=label,
                used_for=list(used_for),
                url=url,
            )
        )


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _active_site_annotations(annotations: Mapping[str, Any]) -> dict[str, Any]:
    """Residue-level sites *only* when a stored source actually assigned them."""
    found: dict[str, Any] = {}
    for key in (
        "active_site",
        "active_sites",
        "binding_site",
        "binding_sites",
        "site",
        "metal_binding",
        "disulfide_bonds",
    ):
        if annotations.get(key):
            found[key] = annotations[key]
    return found


def build_protein_dossier(
    identifier: str,
    *,
    service: Any,
    settings: Any = None,
    thresholds: SimilarityThresholds | None = None,
    include_tools: bool = False,
    include_homologues: bool = True,
    homologue_targets: Mapping[str, str] | None = None,
    structure_limit: int = 5,
) -> ProteinDossier:
    """Assemble the dossier from stored records and (optionally) live tool runs."""
    settings = settings or getattr(service, "settings", None)
    thresholds = thresholds or SimilarityThresholds.from_settings(settings)
    protein = service.get_protein(identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    digest = sequence_sha256(protein.sequence)
    report = validate_sequence(
        protein.sequence,
        protein_id=protein.id,
        external_id=protein.uniprot_accession,
    )
    collector = _GapCollector()
    sections: list[SectionClaim] = []

    # -- identity ---------------------------------------------------------
    identity_content: dict[str, Any] = {
        "protein_id": protein.id,
        "name": protein.name,
        "uniprot_accession": protein.uniprot_accession,
        "uniprot_id": protein.uniprot_id,
        "other_accessions": list(protein.accessions or []),
        "gene_names": list(protein.gene_names or []),
        "ec_numbers": list(protein.ec_numbers or []),
        "protein_family": protein.protein_family,
        "organism_id": protein.organism_id,
        "strain_identifier": protein.strain_identifier,
        "source": protein.source,
        "source_id": protein.source_id,
        "source_url": protein.source_url,
        "verified": protein.verified,
        "sequence_length": len(sequence) if sequence else protein.sequence_length,
        "sequence_sha256": digest,
        "validation": {
            "status": report.status.value,
            "is_valid": report.is_valid,
            "warnings": list(report.warnings),
            "errors": list(report.errors),
            "ambiguous_residues": report.ambiguous_residues,
            "invalid_residues": report.invalid_residues,
            "validation_version": report.validation_version,
        },
    }
    if protein.source:
        collector.cite(
            kind="database_record",
            identifier=f"{protein.source}:{protein.source_id or protein.id}",
            label=f"Stored record from {protein.source}",
            used_for=["identity"],
            url=protein.source_url,
        )
    if not sequence:
        collector.gap(
            "sequence_missing",
            "identity",
            "no sequence is stored for this protein",
            hint="ingest the UniProt or PAZy record that carries the sequence",
            blocks_claim=True,
        )
    if not report.is_valid and sequence:
        collector.gap(
            "sequence_invalid",
            "identity",
            "stored sequence fails validation: " + "; ".join(report.errors or ["unknown"]),
            hint="re-import the sequence from its source; do not edit it in place",
            blocks_claim=True,
        )
    if protein.sequence_length and sequence and protein.sequence_length != len(sequence):
        collector.contradict(
            "sequence_length_mismatch",
            "identity",
            f"stored sequence_length={protein.sequence_length} but the sequence has "
            f"{len(sequence)} residues",
            severity="error",
        )
    if (
        protein.uniprot_accession
        and _ACCESSION_RE.match(identifier.strip())
        and identifier.strip().upper() != protein.uniprot_accession.upper()
    ):
        collector.contradict(
            "identifier_accession_mismatch",
            "identity",
            f"requested identifier {identifier!r} looks like a UniProt accession but the "
            f"record carries {protein.uniprot_accession!r}",
            severity="error",
        )
    sections.append(
        SectionClaim(
            name="identity",
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            label=CLAIM_LABELS[ClaimClass.DATABASE_ANNOTATION.value],
            limitations=["Accession, name and source come from the imported record."],
            content=identity_content,
            citations=[
                f"{protein.source}:{protein.source_id or protein.id}" if protein.source else ""
            ],
        )
    )

    # -- accession ↔ sequence consistency ---------------------------------
    annotations = dict(protein.annotations or {})
    consistency = _consistency_checks(protein, sequence, digest, annotations, collector)
    sections.append(
        SectionClaim(
            name="sequence_consistency",
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            label=CLAIM_LABELS[ClaimClass.SEQUENCE_DERIVED.value],
            limitations=[
                "Consistency means 'the stored annotation agrees with the stored sequence'; "
                "no external re-fetch is performed here.",
            ],
            content=consistency,
        )
    )

    # -- experimental evidence and substrate context -----------------------
    from enzyme_x.database.repositories import ExperimentRepository  # noqa: PLC0415

    experiments = list(
        ExperimentRepository(service.repo.session).list(protein_id=protein.id, limit=500)
    )
    evidence_content = _experiment_summary(experiments, collector, session=service.repo.session)
    sections.append(
        SectionClaim(
            name="experimental_evidence",
            claim_class=ClaimClass.EXPERIMENTAL_MEASUREMENT,
            label=CLAIM_LABELS[ClaimClass.EXPERIMENTAL_MEASUREMENT.value],
            limitations=[
                "Each value is reproduced from its source record; conditions travel with it.",
                "Oligomer-only observations are kept separate from polymer-material ones.",
            ],
            content=evidence_content,
            citations=[str(item.publication_id) for item in experiments if item.publication_id][
                :20
            ],
        )
    )

    # -- family / domain annotations --------------------------------------
    stored_families = {
        key: annotations[key]
        for key in ("interpro", "pfam", "domains", "protein_families", "ec_numbers")
        if annotations.get(key)
    }
    family_content: dict[str, Any] = {"stored_annotations": stored_families}
    if include_tools and sequence:
        pfam = annotate_protein_families(sequence, settings=settings)
        interpro = annotate_protein_interpro(sequence, settings=settings)
        family_content["hmmscan"] = pfam.result
        family_content["interproscan"] = interpro.result
        family_content["tool_status"] = {
            "hmmscan": pfam.status.value,
            "interproscan": interpro.status.value,
        }
        collector.artifacts.extend(pfam.artifacts)
        collector.artifacts.extend(interpro.artifacts)
        for tool_outcome in (pfam, interpro):
            if not tool_outcome.ok:
                collector.gap(
                    f"{tool_outcome.operation.replace('.', '_')}_unavailable",
                    "families",
                    tool_outcome.warnings[0] if tool_outcome.warnings else "tool did not run",
                    hint="install the tool and/or point the configuration at its database",
                )
            else:
                collector.cite(
                    kind="tool",
                    identifier=tool_outcome.operation,
                    label=f"{tool_outcome.operation} ({tool_outcome.software})",
                    used_for=["families"],
                )
    elif not stored_families:
        collector.gap(
            "families_not_annotated",
            "families",
            "no family or domain annotation is stored, and live annotation was not requested",
            hint="re-run with tool annotations enabled (needs InterProScan or a Pfam HMM database)",
        )
    sections.append(
        SectionClaim(
            name="families",
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            label=CLAIM_LABELS[ClaimClass.DATABASE_ANNOTATION.value],
            limitations=[
                "Family membership is an annotation; it does not establish PET-degrading activity.",
            ],
            content=family_content,
        )
    )

    # -- homologues / clusters -------------------------------------------
    homologue_content = _homologue_section(
        protein=protein,
        sequence=sequence,
        service=service,
        settings=settings,
        thresholds=thresholds,
        include=include_homologues,
        explicit_targets=homologue_targets,
        collector=collector,
    )
    sections.append(
        SectionClaim(
            name="homologues",
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            label=CLAIM_LABELS[ClaimClass.SEQUENCE_DERIVED.value],
            limitations=[
                "Identity and coverage are thresholded at the configured values "
                f"(homology ≥ {thresholds.identity_homology_min}, coverage ≥ "
                f"{thresholds.coverage_min}).",
                "A homologues list is not a phylogeny and does not transfer function.",
            ],
            content=homologue_content,
        )
    )

    # -- structures -------------------------------------------------------
    structures = list(service.repo.structures_for(protein.id))[:structure_limit]
    structure_content = _structure_section(
        structures, collector, settings, include_tools=include_tools
    )
    sections.append(
        SectionClaim(
            name="structure",
            claim_class=ClaimClass.STRUCTURE_DERIVED,
            label=CLAIM_LABELS[ClaimClass.STRUCTURE_DERIVED.value],
            limitations=[
                "A predicted structure is model output; only 'experimental' rows are "
                "observed structures.",
                "Confidence values (pLDDT/pTM) are model confidence, not measured quality.",
            ],
            content=structure_content,
        )
    )

    # -- active site / residues ------------------------------------------
    sites = _active_site_annotations(annotations)
    site_content: dict[str, Any] = {
        "supported": bool(sites),
        "annotations": sites,
        "source": protein.source if sites else None,
    }
    if not sites:
        collector.gap(
            "active_site_unresolved",
            "active_site",
            "no source in this deployment assigns active-site or binding residues",
            hint="import UniProt site features or run InterProScan; do not infer residues "
            "from a predicted structure without saying so",
        )
    else:
        collector.cite(
            kind="annotation",
            identifier=f"{protein.source}:{protein.source_id or protein.id}:sites",
            label="Residue-level site annotations from the stored record",
            used_for=["active_site"],
        )
    sections.append(
        SectionClaim(
            name="active_site",
            claim_class=ClaimClass.DATABASE_ANNOTATION,
            label=CLAIM_LABELS[ClaimClass.DATABASE_ANNOTATION.value],
            limitations=[
                "Only annotations that a source explicitly recorded are shown; nothing is "
                "guessed from geometry.",
            ],
            content=site_content,
        )
    )

    # -- descriptors ------------------------------------------------------
    descriptors = _descriptor_section(service, identifier, sequence, collector)
    sections.append(
        SectionClaim(
            name="descriptors",
            claim_class=ClaimClass.SEQUENCE_DERIVED,
            label=CLAIM_LABELS[ClaimClass.SEQUENCE_DERIVED.value],
            limitations=["Descriptors are computed from the sequence; they are not assays."],
            content=descriptors,
        )
    )

    # -- embeddings -------------------------------------------------------
    embeddings = _embedding_section(service, protein.id, digest, collector)
    sections.append(
        SectionClaim(
            name="embeddings",
            claim_class=ClaimClass.MODEL_PREDICTION,
            label=CLAIM_LABELS[ClaimClass.MODEL_PREDICTION.value],
            limitations=[
                "Embeddings are learned representations tied to a model revision; a change "
                "of revision invalidates direct comparison.",
            ],
            content=embeddings,
        )
    )

    # -- status -----------------------------------------------------------
    blocking = [gap for gap in collector.gaps if gap.blocks_claim]
    errors = [item for item in collector.contradictions if item.severity == "error"]
    status = "blocked" if blocking or errors else ("partial" if collector.gaps else "complete")

    return ProteinDossier(
        identifier=identifier,
        protein_id=protein.id,
        name=protein.name,
        uniprot_accession=protein.uniprot_accession,
        sequence_length=len(sequence) if sequence else protein.sequence_length,
        sequence_sha256=digest,
        status=status,
        sections=sections,
        gaps=collector.gaps,
        contradictions=collector.contradictions,
        citations=collector.citations,
        thresholds=thresholds,
        artifacts=collector.artifacts,
    )


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------


def _consistency_checks(
    protein: Any,
    sequence: str | None,
    digest: str | None,
    annotations: Mapping[str, Any],
    collector: _GapCollector,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.append(
        {
            "check": "sequence_sha256_matches_stored_annotation",
            "expected": annotations.get("sequence_sha256"),
            "observed": digest,
            "agrees": (
                None
                if not annotations.get("sequence_sha256")
                else str(annotations["sequence_sha256"]) == digest
            ),
        }
    )
    annotated_length = annotations.get("sequence_length") or annotations.get(
        "uniprot_sequence_length"
    )
    checks.append(
        {
            "check": "sequence_length_matches_stored_annotation",
            "expected": annotated_length,
            "observed": len(sequence) if sequence else None,
            "agrees": (
                None
                if annotated_length is None or sequence is None
                else int(annotated_length) == len(sequence)
            ),
        }
    )
    for check in checks:
        if check["agrees"] is False:
            collector.contradict(
                f"{check['check']}_failed",
                "sequence_consistency",
                f"stored annotation and stored sequence disagree: {check['expected']} vs "
                f"{check['observed']}",
                severity="error",
            )
    if protein.uniprot_accession and not sequence:
        collector.gap(
            "accession_without_sequence",
            "sequence_consistency",
            "an accession is recorded but no sequence is stored, so accession↔sequence "
            "consistency cannot be checked",
            hint="fetch the UniProt entry for the accession",
        )
    return {
        "checks": checks,
        "checked": [check["check"] for check in checks if check["agrees"] is not None],
        "note": "Only stored values are compared; nothing is re-downloaded.",
    }


def _substrate_details(session: Any, experiments: Sequence[Any]) -> dict[str, Any]:
    """Substrate rows for the stored measurements (material detail, not a new claim)."""
    if session is None:
        return {}
    ids = {item.substrate_id for item in experiments if item.substrate_id}
    if not ids:
        return {}
    from enzyme_x.database.models import Substrate  # noqa: PLC0415

    rows = session.query(Substrate).filter(Substrate.id.in_(ids))
    return {row.id: row for row in rows}


def _experiment_summary(
    experiments: Sequence[Any],
    collector: _GapCollector,
    *,
    session: Any = None,
) -> dict[str, Any]:
    if not experiments:
        collector.gap(
            "no_experiments",
            "experimental_evidence",
            "no experimentally reported measurements are stored for this protein",
            hint="import PAZy assays or a publication's measurements",
            blocks_claim=True,
        )
        return {"count": 0, "by_material_category": {}, "measurements": []}

    categories = Counter((item.material_category or "unknown") for item in experiments)
    evidence_status = Counter((item.evidence_status or "unknown") for item in experiments)
    substrates = _substrate_details(session, experiments)
    measurements = []
    for item in experiments[:50]:
        substrate = substrates.get(str(item.substrate_id)) if item.substrate_id else None
        measurements.append(
            {
                "experiment_id": item.id,
                "endpoint": item.endpoint,
                "metric_type": item.metric_type,
                "material_name": getattr(substrate, "name", None) or item.material_name,
                "material_category": item.material_category,
                "substrate": {
                    "id": getattr(substrate, "id", None),
                    "name": getattr(substrate, "name", None),
                    "abbreviation": getattr(substrate, "abbreviation", None),
                    "polymer_classification": getattr(substrate, "polymer_classification", None),
                    "chemical_classification": getattr(substrate, "chemical_classification", None),
                    "properties": dict(item.substrate_properties or {}),
                },
                "material_note": material_claim_note(item.material_category),
                "value": item.value,
                "value_text": item.value_text,
                "unit": item.unit,
                "normalized_value": item.normalized_value,
                "normalized_unit": item.normalized_unit,
                "conditions": {
                    "temperature_c": item.temperature_c,
                    "ph": item.ph,
                    "duration": [item.duration_value, item.duration_unit],
                    "enzyme_concentration": [
                        item.enzyme_concentration_value,
                        item.enzyme_concentration_unit,
                    ],
                },
                "assay_method": item.assay_method,
                "degradation_products": list(item.degradation_products or []),
                "evidence_status": item.evidence_status,
                "limitations": item.limitations,
                "publication_id": item.publication_id,
                "source": item.source,
            }
        )
    polymer = categories.get("polymer", 0)
    if polymer == 0:
        collector.gap(
            "no_polymer_material_evidence",
            "experimental_evidence",
            "no stored measurement uses a polymer PET material; oligomer/monomer-only "
            "evidence does not demonstrate breakdown of solid PET",
            hint="import a material-level assay (film, powder, nanoparticle) or state the "
            "limitation explicitly",
            blocks_claim=True,
        )
    unknown = categories.get("unknown", 0)
    if unknown:
        collector.gap(
            "material_category_unknown",
            "experimental_evidence",
            f"{unknown} measurement(s) have no established substrate material category",
            hint="re-import with PAZy material metadata or classify the substrate explicitly",
        )
    return {
        "count": len(experiments),
        "by_material_category": dict(sorted(categories.items())),
        "by_evidence_status": dict(sorted(evidence_status.items())),
        "measurements": measurements,
        "note": (
            "Material category is reported per measurement. Oligomer-only results are "
            "kept distinct from polymer-material results."
        ),
    }


def _homologue_section(
    *,
    protein: Any,
    sequence: str | None,
    service: Any,
    settings: Any,
    thresholds: SimilarityThresholds,
    include: bool,
    explicit_targets: Mapping[str, str] | None,
    collector: _GapCollector,
) -> dict[str, Any]:
    if not include:
        collector.gap(
            "homologue_search_skipped",
            "homologues",
            "homologue search was not requested for this dossier",
            hint="enable homologue search or pass explicit comparison targets",
        )
        return {"searched": False, "hits": []}
    if not sequence:
        return {"searched": False, "hits": [], "reason": "no sequence available"}

    targets = dict(explicit_targets or {})
    if not targets:
        others = service.proteins_with_sequences(limit=500)
        for row in others:
            if row.id == protein.id:
                continue
            other = normalize_sequence_for_analysis(row.sequence)
            if other:
                targets[row.uniprot_accession or row.name or row.id] = other
    if not targets:
        collector.gap(
            "no_homologue_targets",
            "homologues",
            "no other stored sequences are available to search against",
            hint="ingest the PAZy/UniProt PETase set or pass explicit targets",
        )
        return {"searched": False, "hits": []}

    outcome = search_sequence_homologues(
        sequence,
        targets=targets,
        settings=settings,
        thresholds=thresholds,
    )
    if not outcome.ok:
        collector.gap(
            "homologue_search_unavailable",
            "homologues",
            outcome.warnings[0] if outcome.warnings else "homologue search did not run",
            hint="install MMseqs2 (mmseqs on PATH) and re-run",
        )
        return {"searched": False, "hits": [], "tool_status": outcome.status.value}
    collector.artifacts.extend(outcome.artifacts)
    collector.cite(
        kind="tool",
        identifier="sequence.mmseqs_search",
        label=f"MMseqs2 search ({outcome.software.get('mmseqs2')})",
        used_for=["homologues"],
    )
    hits = outcome.result.get("hits", [])
    above = [hit for hit in hits if hit.get("relation") in {"identical", "homologue_inferred"}]
    pairs_sensitivity: list[dict[str, Any]] = []
    for hit in above[:10]:
        target_sequence = targets.get(str(hit.get("target") or hit.get("target_id") or ""))
        if not target_sequence:
            continue
        comparison = compare_sequences(
            sequence, target_sequence, target_id=str(hit.get("target")), thresholds=thresholds
        )
        pairs_sensitivity.append(
            {
                "target": comparison.target_id,
                "identity": comparison.identity,
                "coverage": comparison.coverage,
                "relation": comparison.relation.value,
                "sensitivity": comparison.sensitivity,
            }
        )
    return {
        "searched": True,
        "target_count": len(targets),
        "hit_count": len(hits),
        "homologue_count": len(above),
        "hits": hits,
        "above_threshold": above,
        "threshold_sensitivity": pairs_sensitivity,
        "tool_status": outcome.status.value,
        "parameters": outcome.parameters,
    }


def _structure_section(
    structures: Sequence[Any],
    collector: _GapCollector,
    settings: Any,
    *,
    include_tools: bool = False,
) -> dict[str, Any]:
    if not structures:
        collector.gap(
            "no_structures",
            "structure",
            "no experimental or predicted structure is stored for this protein",
            hint="fetch an AlphaFold DB model or a PDB entry, then analyse it",
        )
        return {"count": 0, "structures": []}
    rows = []
    for row in structures:
        claim = structure_claim_class(row.classification)
        checksum = row.coordinate_checksum
        path = None
        if row.coordinate_path:
            candidate = Path(row.coordinate_path)
            if not candidate.is_absolute() and settings is not None:
                candidate = Path(settings.structures_dir) / row.coordinate_path
            path = candidate
        verified = None
        if path is not None and path.is_file() and checksum:
            verified = _sha256_file(path) == checksum
        if verified is False:
            collector.contradict(
                "structure_checksum_mismatch",
                "structure",
                f"coordinate file for {row.external_id} no longer matches its recorded checksum",
                severity="error",
                records=[row.id],
            )
        rows.append(
            {
                "structure_id": row.id,
                "source": row.source,
                "external_id": row.external_id,
                "classification": row.classification,
                "claim_class": claim.value,
                "experimental_method": row.experimental_method,
                "resolution": row.resolution,
                "model_version": row.model_version,
                "coordinate_format": row.coordinate_format,
                "coordinate_checksum": checksum,
                "checksum_verified": verified,
                "coverage": row.coverage,
                "sequence_mapping_status": row.sequence_mapping_status,
                "confidence": row.confidence_metadata,
                "source_url": row.source_url,
            }
        )
        collector.cite(
            kind="structure",
            identifier=f"{row.source}:{row.external_id}",
            label=f"{row.source} {row.external_id} ({row.classification})",
            used_for=["structure"],
            url=row.source_url,
        )
    experimental = [row for row in rows if row["classification"] == "experimental"]
    predicted = [row for row in rows if row["classification"] != "experimental"]
    tool_results: dict[str, Any] = {}
    if include_tools:
        target = next(
            (row for row in rows if row.get("checksum_verified") is not None),
            rows[0],
        )
        path = next(
            (
                candidate
                for candidate in _structure_paths(structures, settings)
                if candidate.is_file()
            ),
            None,
        )
        if path is None:
            collector.gap(
                "structure_file_missing",
                "structure",
                "no coordinate file is available on disk, so DSSP/FreeSASA cannot run",
                hint="download the coordinates for the stored structure",
            )
        else:
            dssp = analyse_secondary_structure(path, settings=settings)
            sasa = analyse_solvent_accessibility(path, settings=settings)
            tool_results = {
                "structure": target.get("external_id"),
                "dssp": dssp.result,
                "freesasa": sasa.result,
                "tool_status": {"dssp": dssp.status.value, "freesasa": sasa.status.value},
            }
            collector.artifacts.extend(dssp.artifacts)
            collector.artifacts.extend(sasa.artifacts)
            for tool_outcome in (dssp, sasa):
                if not tool_outcome.ok:
                    collector.gap(
                        f"{tool_outcome.operation.replace('.', '_')}_unavailable",
                        "structure",
                        tool_outcome.warnings[0] if tool_outcome.warnings else "tool did not run",
                        hint="install the binary or set its path in the configuration",
                    )
    if not experimental:
        collector.gap(
            "no_experimental_structure",
            "structure",
            "only predicted structures are stored; no experimentally resolved structure "
            "is available for this protein",
            hint="fetch a PDB entry or a homologuous experimental structure",
        )
    payload = {
        "count": len(rows),
        "experimental_count": len(experimental),
        "predicted_count": len(predicted),
        "structures": rows,
    }
    if tool_results:
        payload["tool_analyses"] = tool_results
    return payload


def _structure_paths(structures: Sequence[Any], settings: Any) -> list[Path]:
    paths: list[Path] = []
    for row in structures:
        if not row.coordinate_path:
            continue
        candidate = Path(row.coordinate_path)
        if not candidate.is_absolute() and settings is not None:
            candidate = Path(settings.structures_dir) / row.coordinate_path
        paths.append(candidate)
    return paths


def _descriptor_section(
    service: Any, identifier: str, sequence: str | None, collector: _GapCollector
) -> dict[str, Any]:
    if not sequence:
        collector.gap(
            "descriptors_unavailable",
            "descriptors",
            "descriptors need a sequence and none is stored",
        )
        return {"available": False}
    try:
        features = service.analyze_protein(identifier, save=False)
    except Exception as exc:  # noqa: BLE001 - reported as a gap, not raised
        collector.gap(
            "descriptors_failed",
            "descriptors",
            f"descriptor computation failed: {exc}",
            hint="inspect the feature registry versions and the stored sequence",
        )
        return {"available": False}
    values = features.get("features") or features.get("values") or []
    schema_version = features.get("feature_schema_version") or features.get("version")
    compact = {}
    if isinstance(values, list):
        for item in values[:60]:
            if isinstance(item, dict) and item.get("name"):
                compact[item["name"]] = item.get("value")
    return {
        "available": True,
        "feature_set_version": schema_version,
        "descriptors": compact,
        "feature_count": len(values) if isinstance(values, list) else 0,
    }


def _embedding_section(
    service: Any, protein_id: str, digest: str | None, collector: _GapCollector
) -> dict[str, Any]:
    rows = list(service.repo.embeddings_for(protein_id))
    if not rows:
        collector.gap(
            "no_embeddings",
            "embeddings",
            "no embeddings are stored for this protein",
            hint="run `enzyme-x embeddings generate` for one of the registered models",
        )
        return {"count": 0, "models": []}
    models = []
    for row in rows:
        models.append(
            {
                "model_name": row.model_name,
                "model_id": row.model_id,
                "model_revision": row.model_revision,
                "dimension": row.dimension,
                "layer_index": row.layer_index,
                "pooling": row.pooling,
                "is_chunked": row.is_chunked,
                "artifact_path": row.artifact_path,
                "artifact_checksum": row.artifact_checksum,
                "sequence_sha256": row.sequence_sha256,
                "matches_current_sequence": (None if not digest else row.sequence_sha256 == digest),
            }
        )
        collector.cite(
            kind="embedding",
            identifier=f"{row.model_name}:{row.model_revision or 'unversioned'}",
            label=f"{row.model_name} embedding ({row.dimension}d)",
            used_for=["embeddings"],
        )
    stale = [item for item in models if item["matches_current_sequence"] is False]
    if stale:
        collector.contradict(
            "embedding_sequence_mismatch",
            "embeddings",
            f"{len(stale)} stored embedding(s) were computed from a different sequence",
            severity="warning",
            records=[str(item["model_name"]) for item in stale][:5],
        )
    revisions = {item["model_revision"] for item in models}
    return {
        "count": len(models),
        "models": models,
        "distinct_revisions": sorted(str(item) for item in revisions),
        "comparable": len(revisions) == 1,
        "note": "Embeddings from different revisions are not directly comparable.",
    }


def render_markdown(dossier: ProteinDossier) -> str:
    """Human-readable dossier for a CLI or a review note."""
    lines: list[str] = [
        f"# Protein dossier: {dossier.uniprot_accession or dossier.name or dossier.protein_id}",
        "",
        f"- **status**: {dossier.status}",
        f"- **sequence**: {dossier.sequence_length or 'unknown'} residues "
        f"(sha256 {str(dossier.sequence_sha256)[:12]}…)"
        if dossier.sequence_sha256
        else "- **sequence**: not stored",
        f"- **thresholds**: homology ≥ {dossier.thresholds.identity_homology_min}, "
        f"coverage ≥ {dossier.thresholds.coverage_min}, "
        f"E-value ≤ {dossier.thresholds.evalue_max}",
        "",
        f"_{dossier.statement}_",
        "",
    ]
    for section in dossier.sections:
        lines.append(f"## {section.name}")
        lines.append(f"*{section.claim_class.value}* — {section.label}")
        if section.limitations:
            lines.append("")
            for limitation in section.limitations:
                lines.append(f"- limitation: {limitation}")
        content = section.content
        highlights = _section_highlights(section.name, content)
        if highlights:
            lines.append("")
            lines.extend(highlights)
        lines.append("")
    if dossier.contradictions:
        lines.append("## contradictions")
        for item in dossier.contradictions:
            lines.append(f"- **{item.severity}** `{item.code}`: {item.message}")
        lines.append("")
    if dossier.gaps:
        lines.append("## evidence gaps")
        for gap in dossier.gaps:
            suffix = f" → {gap.resolution_hint}" if gap.resolution_hint else ""
            lines.append(f"- `{gap.code}` ({gap.section}): {gap.message}{suffix}")
        lines.append("")
    if dossier.citations:
        lines.append("## citations")
        for entry in dossier.citations:
            lines.append(f"- {entry.kind}: {entry.identifier} — {entry.label}")
        lines.append("")
    return "\n".join(lines)


def _section_highlights(name: str, content: Mapping[str, Any]) -> list[str]:
    if name == "experimental_evidence":
        if not content.get("count"):
            return ["No measurements stored."]
        counts = ", ".join(
            f"{key}={value}" for key, value in (content.get("by_material_category") or {}).items()
        )
        return [f"- measurements: {content['count']} ({counts})"]
    if name == "structure":
        return [
            f"- structures: {content.get('count', 0)} "
            f"(experimental {content.get('experimental_count', 0)}, "
            f"predicted {content.get('predicted_count', 0)})"
        ]
    if name == "homologues":
        if not content.get("searched"):
            return ["- not searched"]
        return [
            f"- hits above threshold: {content.get('homologue_count', 0)} of "
            f"{content.get('hit_count', 0)} hits against {content.get('target_count', 0)} targets"
        ]
    if name == "active_site":
        return ["- " + ("annotated" if content.get("supported") else "not supported by any source")]
    if name == "embeddings":
        return [f"- embeddings stored: {content.get('count', 0)}"]
    return []


__all__ = [
    "DOSSIER_VERSION",
    "CitationEntry",
    "Contradiction",
    "EvidenceGap",
    "ProteinDossier",
    "SectionClaim",
    "build_protein_dossier",
    "render_markdown",
]
