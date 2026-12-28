"""Service-facing operations: the calls an agent actually makes.

Each function takes the *existing* :class:`ProteinIntelligenceService` (plus, for
predictions, the model gateway) and returns an :class:`OperationOutcome`. Nothing
here reaches around those services: retrieval, storage, descriptors, embeddings
and structure records all come from them, so there is a single implementation of
each piece of science.

Predictions are only ever produced through the model gateway, which stamps the
result with ``GENERATED_HYPOTHESIS``/``COMPUTATIONAL_PREDICTION`` and never lets a
prediction look like a measurement. Nothing here writes ``Experiment`` rows.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.protein_intelligence.operations.artifacts import utcnow_iso
from enzyme_x.protein_intelligence.operations.external import structure_checksum
from enzyme_x.protein_intelligence.operations.results import (
    OperationOutcome,
    OperationStatus,
    detect_software_version,
    failed,
    outcome,
    unavailable,
)
from enzyme_x.protein_intelligence.operations.semantics import (
    ClaimClass,
    InteractionScope,
    interpretation_limits,
    material_claim_note,
    structure_claim_class,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
    validate_sequence,
)

CURATED_ANNOTATION_KEYS = (
    "function",
    "catalytic_activity",
    "cofactor",
    "subunit",
    "subcellular_location",
    "tissue_specificity",
    "developmental_stage",
    "induction",
    "domain",
    "ptm",
    "similarity",
    "caution",
    "active_site",
    "active_sites",
    "binding_site",
    "binding_sites",
    "metal_binding",
    "disulfide_bonds",
    "ec_numbers",
    "keywords",
    "pathway",
    "interpro",
    "pfam",
)


def _run_coro(coro: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    """Run an awaitable from sync code, isolating it when a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro())
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["value"] = asyncio.run(coro())
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _missing_protein(service: Any, identifier: str) -> OperationOutcome:
    from enzyme_x.core.exceptions import NotFoundError  # noqa: PLC0415

    row = service.proteins.resolve(identifier)
    if row is not None:
        raise NotFoundError("Protein", identifier)  # pragma: no cover - defensive
    return failed(
        "protein.resolve",
        f"no stored protein matches {identifier!r}; resolve by UniProt accession, record "
        "id or name — nothing was guessed",
    )


# ---------------------------------------------------------------------------
# resolution + sequence/annotation retrieval
# ---------------------------------------------------------------------------


def resolve_protein(service: Any, identifier: str) -> OperationOutcome:
    """Resolve an identifier to exactly one stored protein record."""
    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    matched_by = _matched_by(protein, identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    return outcome(
        "protein.resolve",
        result={
            "protein_id": protein.id,
            "name": protein.name,
            "uniprot_accession": protein.uniprot_accession,
            "uniprot_id": protein.uniprot_id,
            "other_accessions": list(protein.accessions or []),
            "gene_names": list(protein.gene_names or []),
            "ec_numbers": list(protein.ec_numbers or []),
            "protein_family": protein.protein_family,
            "organism_id": protein.organism_id,
            "source": protein.source,
            "source_id": protein.source_id,
            "source_url": protein.source_url,
            "verified": protein.verified,
            "matched_by": matched_by,
            "has_sequence": bool(sequence),
            "sequence_length": len(sequence) if sequence else protein.sequence_length,
            "sequence_sha256": sequence_sha256(protein.sequence),
            "candidates": _resolution_candidates(service, identifier),
        },
        parameters={"identifier": identifier},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[value for value in (protein.uniprot_accession, protein.id) if value],
        limitations=["resolution is exact against stored records; no fuzzy or network lookup"],
    )


def _matched_by(protein: Any, identifier: str) -> str:
    needle = identifier.strip().lower()
    checks = (
        ("uniprot_accession", protein.uniprot_accession),
        ("uniprot_id", protein.uniprot_id),
        ("record_id", protein.id),
        ("name", protein.name),
        ("source_id", protein.source_id),
    )
    for label, value in checks:
        if value and str(value).strip().lower() == needle:
            return label
    for value in protein.accessions or []:
        if str(value).strip().lower() == needle:
            return "other_accession"
    return "database_lookup"


def _resolution_candidates(service: Any, identifier: str, limit: int = 5) -> list[dict[str, Any]]:
    """Other records a looser match would return, so a reviewer can spot ambiguity."""
    needle = identifier.strip().lower()
    matches: list[dict[str, Any]] = []
    for row in service.proteins_with_sequences(limit=2000):
        haystack = " ".join(
            str(value)
            for value in (row.name, row.uniprot_accession, *(row.gene_names or []))
            if value
        ).lower()
        if needle and needle in haystack:
            matches.append(
                {
                    "protein_id": row.id,
                    "name": row.name,
                    "uniprot_accession": row.uniprot_accession,
                }
            )
        if len(matches) >= limit:
            break
    return matches


def retrieve_sequence_and_annotation(service: Any, identifier: str) -> OperationOutcome:
    """Stored sequence plus the UniProt-style annotation fields this deployment holds."""
    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    report = validate_sequence(
        protein.sequence, protein_id=protein.id, external_id=protein.uniprot_accession
    )
    annotations = dict(protein.annotations or {})
    curated = {key: annotations[key] for key in CURATED_ANNOTATION_KEYS if annotations.get(key)}
    uncurated = sorted(set(annotations) - set(curated))
    status = OperationStatus.OK
    warnings: list[str] = []
    if not sequence:
        status = OperationStatus.PARTIAL
        warnings.append("no sequence is stored for this protein")
    if not curated:
        status = OperationStatus.PARTIAL
        warnings.append(
            "no curated UniProt annotation fields are stored; nothing was fetched over the network"
        )
    if not report.is_valid and sequence:
        status = OperationStatus.PARTIAL
        warnings.append("stored sequence fails validation: " + "; ".join(report.errors))
    return outcome(
        "protein.sequence_annotation",
        result={
            "protein_id": protein.id,
            "uniprot_accession": protein.uniprot_accession,
            "sequence": sequence,
            "sequence_length": len(sequence) if sequence else protein.sequence_length,
            "sequence_sha256": sequence_sha256(protein.sequence),
            "validation": {
                "status": report.status.value,
                "is_valid": report.is_valid,
                "warnings": list(report.warnings),
                "errors": list(report.errors),
                "ambiguous_residues": report.ambiguous_residues,
                "invalid_residues": report.invalid_residues,
            },
            "annotations": curated,
            "other_annotation_keys": uncurated,
            "annotation_source": protein.source,
        },
        status=status,
        warnings=warnings,
        parameters={"identifier": identifier, "curated_keys": list(CURATED_ANNOTATION_KEYS)},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[value for value in (protein.uniprot_accession, protein.source_id) if value],
        limitations=[
            "annotations are reproduced from the imported record; they are not re-verified",
            "sequence is returned verbatim after validation, never repaired",
        ],
    )


# ---------------------------------------------------------------------------
# structures
# ---------------------------------------------------------------------------


def list_structures(service: Any, identifier: str, *, limit: int = 10) -> OperationOutcome:
    """Stored experimental and predicted structures with provenance and checksums."""
    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    rows = list(service.repo.structures_for(protein.id))[:limit]
    items = [
        {
            "structure_id": row.id,
            "source": row.source,
            "external_id": row.external_id,
            "classification": row.classification,
            "claim_class": structure_claim_class(row.classification).value,
            "experimental_method": row.experimental_method,
            "resolution": row.resolution,
            "model_version": row.model_version,
            "coordinate_path": row.coordinate_path,
            "coordinate_checksum": row.coordinate_checksum,
            "coordinate_format": row.coordinate_format,
            "coverage": row.coverage,
            "sequence_mapping_status": row.sequence_mapping_status,
            "confidence": row.confidence_metadata,
            "source_url": row.source_url,
        }
        for row in rows
    ]
    return outcome(
        "protein.structures",
        result={
            "protein_id": protein.id,
            "count": len(items),
            "experimental_count": sum(1 for row in rows if row.classification == "experimental"),
            "items": items,
        },
        status=OperationStatus.OK if items else OperationStatus.PARTIAL,
        warnings=[] if items else ["no structure is stored for this protein"],
        parameters={"identifier": identifier, "limit": limit},
        claim_class=ClaimClass.STRUCTURE_DERIVED,
        source_ids=[f"{row.source}:{row.external_id}" for row in rows],
        limitations=[
            "a predicted structure is model output, not an experimentally determined structure"
        ],
    )


def fetch_structure(
    service: Any,
    identifier: str,
    *,
    source: str,
    external_id: str,
    model_version: str | None = None,
    coordinate_url: str | None = None,
    rcsb_adapter: Any = None,
    alphafold_adapter: Any = None,
) -> OperationOutcome:
    """Download, checksum and store one structure that is already registered."""
    row = service.repo.structure_by_external(source, external_id, model_version)
    if row is None:
        return unavailable(
            "protein.structure_fetch",
            f"{source}:{external_id} is not registered for this deployment",
            hints=[
                "register the structure first (structure discovery), then fetch its coordinates"
            ],
            parameters={"source": source, "external_id": external_id},
        )
    try:
        stored = _run_coro(
            lambda: service.download_structure(
                identifier,
                source=source,
                external_id=external_id,
                model_version=model_version,
                rcsb_adapter=rcsb_adapter,
                alphafold_adapter=alphafold_adapter,
                coordinate_url=coordinate_url,
            )
        )
    except EnzymeXError as exc:
        return failed(
            "protein.structure_fetch",
            f"could not fetch {source}:{external_id}: {exc}",
            parameters={"source": source, "external_id": external_id},
        )
    claim = structure_claim_class(stored.get("classification"))
    return outcome(
        "protein.structure_fetch",
        result={**stored, "retrieved_at": utcnow_iso()},
        parameters={
            "source": source,
            "external_id": external_id,
            "model_version": model_version,
            "coordinate_url": coordinate_url,
        },
        software={"http_client": "httpx"},
        artifacts=[
            {
                "kind": "coordinate",
                "uri": stored.get("coordinate_path"),
                "checksum": stored.get("coordinate_checksum"),
                "sha256": stored.get("coordinate_checksum"),
                "size_bytes": stored.get("bytes"),
                "media_type": "chemical/x-mmcif",
                "description": f"{source}:{external_id} coordinates",
            }
        ],
        claim_class=claim,
        source_ids=[f"{source}:{external_id}"],
        limitations=[
            "the stored checksum identifies the bytes this deployment holds",
            *(
                []
                if claim is ClaimClass.EXPERIMENTAL_MEASUREMENT
                else ["this is a predicted model, not an experimentally resolved structure"]
            ),
        ],
    )


def resolve_structure_file(service: Any, structure_id: str) -> OperationOutcome:
    """Resolve a stored structure row to an on-disk path, verifying its checksum."""
    from sqlalchemy import select

    from enzyme_x.database.protein_models import ProteinStructure

    row = service.session.scalar(
        select(ProteinStructure).where(ProteinStructure.id == structure_id)
    )
    if row is None:
        return unavailable(
            "protein.structure_file",
            f"no structure record {structure_id!r}",
            hints=["query list_structures for a valid structure id"],
        )
    path = service._structure_path(row)  # noqa: SLF001 - the service owns path resolution
    if not path.is_file():
        return unavailable(
            "protein.structure_file",
            f"coordinates for {row.external_id} are not on disk",
            hints=["fetch the structure before analysing it"],
        )
    digest = structure_checksum(path)
    return outcome(
        "protein.structure_file",
        result={
            "structure_id": row.id,
            "external_id": row.external_id,
            "path": str(path),
            "checksum": digest,
            "recorded_checksum": row.coordinate_checksum,
            "checksum_matches": (
                None if not row.coordinate_checksum else digest == row.coordinate_checksum
            ),
        },
        status=(
            OperationStatus.OK
            if row.coordinate_checksum in (None, digest)
            else OperationStatus.PARTIAL
        ),
        warnings=(
            []
            if row.coordinate_checksum in (None, digest)
            else ["the coordinate file no longer matches its recorded checksum"]
        ),
        claim_class=structure_claim_class(row.classification),
    )


# ---------------------------------------------------------------------------
# descriptors, embeddings, prediction
# ---------------------------------------------------------------------------


def compute_descriptors(service: Any, identifier: str, *, save: bool = False) -> OperationOutcome:
    """Physicochemical descriptors computed by the existing feature extractor."""
    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    if not sequence:
        return unavailable(
            "protein.descriptors",
            "descriptors need a sequence and none is stored",
            hints=["import the sequence before requesting descriptors"],
        )
    analysis = service.analyze_protein(identifier, save=save)
    values = analysis.get("features") or []
    return outcome(
        "protein.descriptors",
        result={
            "protein_id": protein.id,
            "sequence_sha256": sequence_sha256(protein.sequence),
            "feature_schema_version": analysis.get("feature_schema_version"),
            "feature_set_id": analysis.get("feature_set_id"),
            "features": values,
            "descriptors": {
                item["name"]: item.get("value")
                for item in values
                if isinstance(item, dict) and item.get("name")
            },
        },
        parameters={"identifier": identifier, "save": save},
        software={"biopython": detect_software_version("biopython")},
        claim_class=ClaimClass.SEQUENCE_DERIVED,
        source_ids=[protein.id],
        limitations=["descriptors are computed from the sequence; they are not measurements"],
    )


def embedding_coverage(service: Any, identifier: str) -> OperationOutcome:
    """Which registered models have an embedding for this protein, and at what revision."""
    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    digest = sequence_sha256(protein.sequence)
    stored = list(service.repo.embeddings_for(protein.id))
    registered: list[dict[str, Any]] = []
    try:
        registered = [
            {
                "model_key": item.get("key") or item.get("name"),
                "model_name": item.get("name"),
                "dimension": item.get("dimension"),
                "status": item.get("status"),
            }
            for item in service.models_info()
        ]
    except Exception as exc:  # noqa: BLE001 - reported, never fatal
        registered = [{"error": str(exc)}]
    present = {row.model_name for row in stored}
    items = [
        {
            "model_name": row.model_name,
            "model_id": row.model_id,
            "model_revision": row.model_revision,
            "tokenizer_revision": row.tokenizer_revision,
            "dimension": row.dimension,
            "layer_index": row.layer_index,
            "pooling": row.pooling,
            "is_chunked": row.is_chunked,
            "artifact_path": row.artifact_path,
            "artifact_checksum": row.artifact_checksum,
            "sequence_sha256": row.sequence_sha256,
            "matches_current_sequence": None if not digest else row.sequence_sha256 == digest,
        }
        for row in stored
    ]
    missing = [
        item["model_name"]
        for item in registered
        if item.get("model_name") and item["model_name"] not in present
    ]
    return outcome(
        "protein.embedding_coverage",
        result={
            "protein_id": protein.id,
            "sequence_sha256": digest,
            "stored": items,
            "stored_count": len(items),
            "registered_models": registered,
            "models_without_embedding": missing,
            "distinct_revisions": sorted(
                {str(row.model_revision) for row in stored if row.model_revision}
            ),
        },
        status=OperationStatus.OK if items else OperationStatus.PARTIAL,
        warnings=[] if items else ["no embedding is stored for this protein"],
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[protein.id],
        limitations=[
            "embeddings from different model revisions are not directly comparable",
            "an embedding is a representation, not a functional annotation",
        ],
    )


def predict_structure_hypothesis(
    service: Any,
    gateway: Any,
    identifier: str,
    *,
    nim_key: str = "nim-openfold3",
    output_format: str = "cif",
    diffusion_samples: int = 1,
    sequence: str | None = None,
) -> OperationOutcome:
    """Structure hypothesis for one protein *through the model gateway*.

    The gateway enforces deployment readiness, licensing and the PET scope, and its
    result is labelled a computational prediction. Nothing is stored as a structure
    record by this call and no experimental claim is made.
    """
    from enzyme_x.model_zoo.gateway import StructureMolecule, StructureRequest

    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    candidate = sequence or normalize_sequence_for_analysis(protein.sequence)
    if not candidate:
        return unavailable(
            "protein.structure_prediction",
            "structure prediction needs a sequence and none is stored",
        )
    request = StructureRequest(
        molecules=[StructureMolecule(type="protein", sequence=candidate, id=str(protein.id)[:4])],
        input_id=protein.uniprot_accession or protein.id,
        diffusion_samples=diffusion_samples,
        output_format=output_format,
    )
    try:
        result = gateway.predict_structure(request, nim_key=nim_key)
    except EnzymeXError as exc:
        return unavailable(
            "protein.structure_prediction",
            f"{nim_key} is not available for this request: {exc}",
            hints=["prediction requires a configured, licensed model deployment"],
            parameters={"nim_key": nim_key},
        )
    envelope = getattr(result, "envelope", None)
    best = getattr(result, "best", None)
    artifacts = [
        {
            "kind": artifact.kind,
            "uri": artifact.path,
            "checksum": artifact.sha256,
            "sha256": artifact.sha256,
            "size_bytes": artifact.size_bytes,
            "media_type": artifact.media_type,
            "description": f"{artifact.model_key} {artifact.kind}",
        }
        for artifact in (envelope.artifacts if envelope else [])
    ]
    return outcome(
        "protein.structure_prediction",
        result={
            "protein_id": protein.id,
            "sequence_sha256": sequence_sha256(candidate),
            "nim_key": nim_key,
            "format": getattr(result, "format", output_format),
            "confidence": {
                "plddt": getattr(best, "complex_plddt_score", None),
                "ptm": getattr(best, "ptm_score", None),
                "pde": getattr(best, "complex_pde_score", None),
            },
            "samples": len(getattr(result, "samples", []) or []),
            "evidence_class": (
                envelope.evidence_class.value
                if envelope is not None
                else "computational_prediction"
            ),
            "deployment": (envelope.deployment.to_dict() if envelope is not None else None),
        },
        parameters={
            "nim_key": nim_key,
            "output_format": output_format,
            "diffusion_samples": diffusion_samples,
        },
        software={"gateway": "enzyme-x.model_zoo.gateway"},
        artifacts=artifacts,
        warnings=list(envelope.warnings) if envelope is not None else [],
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[protein.id, nim_key],
        limitations=[
            "predicted structure — not an experimentally resolved structure",
            "confidence scores are model confidence, not measured accuracy",
            *interpretation_limits("structure_prediction"),
        ],
    )


# ---------------------------------------------------------------------------
# PAZy experimental substrate/assay context
# ---------------------------------------------------------------------------


def experimental_assay_context(
    service: Any, identifier: str, *, limit: int = 100
) -> OperationOutcome:
    """PAZy-style substrate and assay context for one protein, as stored.

    Each measurement keeps the substrate material, the material category, the
    assay conditions and the source. Soluble oligomer/monomer observations stay
    separate from polymer-material ones: the category travels with every row and
    the matching :func:`material_claim_note` says what it does *not* establish.
    """
    from enzyme_x.database.models import Substrate  # noqa: PLC0415
    from enzyme_x.database.repositories import ExperimentRepository  # noqa: PLC0415

    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    experiments = list(
        ExperimentRepository(service.repo.session).list(protein_id=protein.id, limit=limit)
    )
    substrate_ids = {row.substrate_id for row in experiments if row.substrate_id}
    substrates: dict[str, Any] = {}
    if substrate_ids:
        for substrate in service.repo.session.query(Substrate).filter(
            Substrate.id.in_(substrate_ids)
        ):
            substrates[substrate.id] = substrate

    items: list[dict[str, Any]] = []
    categories: dict[str, int] = {}
    evidence_status: dict[str, int] = {}
    for row in experiments:
        category = str(row.material_category or "unknown")
        categories[category] = categories.get(category, 0) + 1
        status_value = str(row.evidence_status or "unknown")
        evidence_status[status_value] = evidence_status.get(status_value, 0) + 1
        substrate = substrates.get(str(row.substrate_id)) if row.substrate_id else None
        items.append(
            {
                "experiment_id": row.id,
                "publication_id": row.publication_id,
                "substrate": {
                    "id": getattr(substrate, "id", None),
                    "name": getattr(substrate, "name", None) or row.material_name,
                    "abbreviation": getattr(substrate, "abbreviation", None),
                    "material_category": category,
                    "polymer_classification": getattr(substrate, "polymer_classification", None),
                    "chemical_classification": getattr(substrate, "chemical_classification", None),
                    "substrate_properties": dict(row.substrate_properties or {}),
                },
                "material_category": category,
                "material_note": material_claim_note(category),
                "endpoint": row.endpoint,
                "metric_type": row.metric_type,
                "analyte": row.analyte,
                "value": row.value,
                "value_text": row.value_text,
                "unit": row.unit,
                "normalized_value": row.normalized_value,
                "normalized_unit": row.normalized_unit,
                "value_is_digitized": row.value_is_digitized,
                "uncertainty": [row.uncertainty_value, row.uncertainty_type],
                "replicate_n": row.replicate_n,
                "conditions": {
                    "temperature_c": row.temperature_c,
                    "ph": row.ph,
                    "duration": [row.duration_value, row.duration_unit],
                    "enzyme_concentration": [
                        row.enzyme_concentration_value,
                        row.enzyme_concentration_unit,
                    ],
                    "reported": dict(row.conditions or {}),
                },
                "assay_method": row.assay_method,
                "degradation_products": list(row.degradation_products or []),
                "evidence_status": status_value,
                "evidence_type": str(row.evidence_type or "unknown"),
                "limitations": row.limitations,
                "source": row.source,
                "source_record_id": row.source_record_id,
            }
        )

    warnings: list[str] = []
    if not items:
        warnings.append(
            "no substrate or assay context is stored for this protein; nothing was inferred"
        )
    elif "polymer" not in categories:
        warnings.append(
            "no measurement uses a polymer PET material, so none of this establishes "
            "breakdown of solid PET"
        )
    if categories.get("unknown"):
        warnings.append(
            f"{categories['unknown']} measurement(s) have no established substrate material "
            "category"
        )
    return outcome(
        "protein.assay_context",
        result={
            "protein_id": protein.id,
            "uniprot_accession": protein.uniprot_accession,
            "count": len(items),
            "by_material_category": dict(sorted(categories.items())),
            "by_evidence_status": dict(sorted(evidence_status.items())),
            "items": items,
            "note": (
                "Material category is reported per measurement; an oligomer-only result is "
                "never summarised as polymer degradation."
            ),
        },
        status=OperationStatus.OK if items else OperationStatus.PARTIAL,
        warnings=warnings,
        parameters={"identifier": identifier, "limit": limit},
        claim_class=ClaimClass.EXPERIMENTAL_MEASUREMENT,
        source_ids=[row.id for row in experiments][:50],
        limitations=[
            "values are reproduced from the imported source record; nothing was re-measured",
            "assay conditions travel with each value and are not normalised across sources",
        ],
    )


# ---------------------------------------------------------------------------
# embeddings (generation + model inventory)
# ---------------------------------------------------------------------------

_ESMC_HINT = "enzyme_x.model_zoo.embeddings.esmc"


def _package_version(name: str) -> str | None:
    """Installed Python package version, or ``None`` when it is not installed."""
    try:
        from importlib import metadata  # noqa: PLC0415

        return metadata.version(name)
    except Exception:  # noqa: BLE001 - optional dependency
        return None


def _embedding_model_catalogue() -> dict[str, dict[str, Any]]:
    """Every embedding model this deployment can generate, from the existing registries."""
    from enzyme_x.protein_intelligence.embeddings.registry import MODEL_DEFINITIONS  # noqa: PLC0415

    catalogue: dict[str, dict[str, Any]] = {}
    for key, definition in MODEL_DEFINITIONS.items():
        catalogue[key] = {
            "key": key,
            "model_name": definition.get("model_name"),
            "model_id": definition.get("model_id"),
            "parameters": definition.get("parameters"),
            "backend": "protein_intelligence.embeddings",
            "note": definition.get("note"),
        }
    try:
        from enzyme_x.model_zoo.embeddings.esmc import ESMC_VARIANTS  # noqa: PLC0415

        for variant, spec in ESMC_VARIANTS.items():
            catalogue.setdefault(
                variant,
                {
                    "key": variant,
                    "model_name": variant,
                    "model_id": spec.get("checkpoint_id"),
                    "parameters": spec.get("parameters"),
                    "backend": _ESMC_HINT,
                    "note": "via the model-zoo ESMC adapter (free for commercial use)",
                },
            )
    except Exception:  # noqa: BLE001 - the zoo is optional at import time
        pass
    for zoo_key in ("esm3-open", "bionemo-esm2", "bionemo-esm1nv"):
        catalogue.setdefault(
            zoo_key,
            {
                "key": zoo_key,
                "model_name": zoo_key,
                "model_id": None,
                "backend": "model_zoo.registry",
                "note": "routed through the model zoo by the service",
            },
        )
    return catalogue


def list_embedding_models(service: Any) -> OperationOutcome:
    """Registered embedding models with their backend and runtime availability."""
    catalogue = _embedding_model_catalogue()
    runtime = {package: _package_version(package) for package in ("torch", "transformers")}
    installed = all(value is not None for value in runtime.values())
    return outcome(
        "protein.embedding_models",
        result={
            "count": len(catalogue),
            "models": sorted(catalogue.values(), key=lambda item: str(item["key"])),
            "runtime": {**runtime, "usable": installed},
        },
        software={**runtime, "numpy": _package_version("numpy")},
        warnings=(
            []
            if installed
            else ["torch and/or transformers are not installed; generation would be refused"]
        ),
        limitations=[
            "listing a model does not download weights; the first generation call does",
            "embedding values are model representations, not functional annotations",
        ],
    )


def generate_embeddings(
    service: Any,
    identifier: str,
    *,
    model_key: str = "esm2",
    force: bool = False,
) -> OperationOutcome:
    """Generate (or reuse) one embedding for a stored protein.

    Reuses ``ProteinIntelligenceService.generate_embedding`` and its
    content-addressed cache; the model revision, layer and pooling travel with the
    artefact so a downstream comparison knows exactly what it is comparing.
    """
    from enzyme_x.protein_intelligence.embeddings.config import (  # noqa: PLC0415
        EmbeddingModelConfig,
    )

    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    if not sequence:
        return unavailable(
            "protein.embedding",
            "an embedding needs a sequence and none is stored",
            hints=["import the sequence before requesting an embedding"],
        )
    catalogue = _embedding_model_catalogue()
    entry = catalogue.get(model_key.lower()) or next(
        (
            item
            for item in catalogue.values()
            if str(item.get("model_id") or "").lower() == model_key.lower()
        ),
        None,
    )
    if entry is None:
        return unavailable(
            "protein.embedding",
            f"{model_key!r} is not a registered embedding model",
            hints=[f"available models: {sorted(catalogue)}"],
            parameters={"model_key": model_key},
        )
    config = EmbeddingModelConfig.from_settings(
        service.settings,
        model_name=str(entry["model_name"]),
        model_id=str(entry["model_id"]) if entry.get("model_id") else None,
    )
    try:
        stored = service.generate_embedding(identifier, config=config, force=force)
    except EnzymeXError as exc:
        guidance = "install the protein extra (torch + transformers) and retry"
        if "saprot" in str(entry["model_name"]).lower():
            guidance = "configure the SaProt 3Di token source (saprot_tokens_file) and retry"
        return unavailable(
            "protein.embedding",
            f"{model_key} could not be run: {exc}",
            hints=[guidance],
            parameters={
                **config.windowing_parameters(),
                "model_key": model_key,
                "force": force,
            },
            checksums={"sequence_sha256": sequence_sha256(protein.sequence) or ""},
        )
    artifact_path = stored.get("artifact_path")
    artifact_checksum = stored.get("artifact_checksum")
    resolved = Path(service.settings.data_dir) / str(artifact_path) if artifact_path else None
    return outcome(
        "protein.embedding",
        result={
            "protein_id": protein.id,
            "sequence_sha256": stored.get("sequence_sha256") or sequence_sha256(protein.sequence),
            "embedding_id": stored.get("embedding_id"),
            "model_key": entry["key"],
            "model_name": stored.get("model_name"),
            "model_revision": stored.get("model_revision"),
            "dimension": stored.get("dimension"),
            "layer_index": stored.get("layer_index"),
            "pooling": stored.get("pooling"),
            "is_chunked": stored.get("is_chunked"),
            "created": stored.get("created"),
            "reused": stored.get("reused"),
            "cache_key": stored.get("cache_key"),
            "windowing": config.windowing_parameters(),
        },
        parameters={
            "model_key": model_key,
            "force": force,
            **config.windowing_parameters(),
            "pooling": config.pooling,
            "layer": config.layer,
        },
        software={
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "numpy": _package_version("numpy"),
        },
        artifacts=(
            [
                {
                    "kind": "embedding",
                    "uri": str(resolved) if resolved else None,
                    "checksum": artifact_checksum,
                    "sha256": artifact_checksum,
                    "media_type": "application/x-npy",
                    "description": f"{stored.get('model_name')} pooled embedding",
                }
            ]
            if artifact_checksum
            else []
        ),
        checksums={
            "sequence_sha256": str(stored.get("sequence_sha256") or ""),
            "artifact_sha256": str(artifact_checksum or ""),
        },
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[protein.id, str(stored.get("model_name") or model_key)],
        limitations=[
            "an embedding is a model representation, not a functional annotation",
            "embeddings from different model revisions are not directly comparable",
            "the cache key covers sequence, model revision, layer, pooling and windowing",
        ],
    )


# ---------------------------------------------------------------------------
# structural features
# ---------------------------------------------------------------------------


def compute_structural_features(
    service: Any,
    identifier: str,
    *,
    source: str,
    external_id: str,
    model_version: str | None = None,
    run_dssp: bool = False,
    run_freesasa: bool = False,
) -> OperationOutcome:
    """Versioned structural descriptor set for one stored structure."""
    row = service.repo.structure_by_external(source, external_id, model_version)
    if row is None:
        return unavailable(
            "protein.structural_features",
            f"{source}:{external_id} is not registered for this deployment",
            hints=["list the stored structures and pick one that is registered"],
            parameters={"source": source, "external_id": external_id},
        )
    try:
        features = service.extract_structural_features(
            identifier,
            source=source,
            external_id=external_id,
            model_version=model_version,
            run_dssp=run_dssp,
            run_freesasa=run_freesasa,
        )
    except EnzymeXError as exc:
        return unavailable(
            "protein.structural_features",
            f"structural features could not be computed: {exc}",
            hints=["fetch the coordinates first, then retry"],
            parameters={"source": source, "external_id": external_id},
        )
    claim = structure_claim_class(features.get("classification"))
    artifact_path = features.get("artifact_path")
    resolved = Path(service.settings.data_dir) / str(artifact_path) if artifact_path else None
    return outcome(
        "protein.structural_features",
        result={
            "protein_id": features.get("protein_id"),
            "structure_id": features.get("structure_id"),
            "source": features.get("source"),
            "external_id": features.get("external_id"),
            "classification": features.get("classification"),
            "claim_class": claim.value,
            "feature_schema_version": features.get("feature_schema_version"),
            "feature_set_id": features.get("feature_set_id"),
            "descriptor_count": features.get("descriptor_count"),
            "descriptors": features.get("descriptor_values"),
            "confidence_kind": features.get("confidence_kind"),
            "coverage": features.get("coverage"),
            "identical_coverage": features.get("identical_coverage"),
            "residue_count": features.get("residue_count"),
            "tools_used": features.get("tools_used"),
        },
        parameters={
            "source": source,
            "external_id": external_id,
            "model_version": model_version,
            "run_dssp": run_dssp,
            "run_freesasa": run_freesasa,
        },
        artifacts=(
            [
                {
                    "kind": "structural_features",
                    "uri": str(resolved) if resolved else None,
                    "checksum": features.get("artifact_checksum"),
                    "sha256": features.get("artifact_checksum"),
                    "media_type": "application/json",
                    "description": (
                        f"structural features for {source}:{external_id} "
                        f"({features.get('feature_schema_version')})"
                    ),
                }
            ]
            if features.get("artifact_checksum")
            else []
        ),
        checksums={"artifact_sha256": str(features.get("artifact_checksum") or "")},
        warnings=list(features.get("warnings") or []),
        claim_class=claim,
        source_ids=[f"{source}:{external_id}"],
        limitations=[
            "a predicted structure's features describe the model, not an observed conformer"
            if claim is ClaimClass.MODEL_PREDICTION
            else "features describe the stored experimental coordinates",
            "confidence values are model confidence, not measured accuracy",
        ],
    )


# ---------------------------------------------------------------------------
# interaction hypotheses (through the gateway)
# ---------------------------------------------------------------------------


def predict_interaction_hypothesis(
    service: Any,
    gateway: Any,
    identifier: str,
    *,
    scope: str,
    partner_sequence: str | None = None,
    ligand_smiles: str | None = None,
    ligand_ccd: str | None = None,
    predict_affinity: bool = False,
    nim_key: str = "nim-boltz2",
    diffusion_samples: int = 1,
) -> OperationOutcome:
    """Complex/interaction hypothesis through the model gateway.

    The *scope* is explicit and decides the caveats that travel with the result:
    soluble-oligomer binding never becomes a polymer-degradation claim, and a
    protein-protein hypothesis never becomes a substrate claim.
    """
    from enzyme_x.model_zoo.gateway import (  # noqa: PLC0415
        ComplexLigand,
        ComplexPolymer,
        ComplexRequest,
    )

    try:
        resolved_scope = InteractionScope(scope)
    except ValueError:
        return failed(
            "protein.interaction_hypothesis",
            f"{scope!r} is not a recognised interaction scope; choose from "
            f"{[item.value for item in InteractionScope]}",
            claim_class=ClaimClass.MODEL_PREDICTION,
        )
    protein = service.proteins.resolve(identifier)
    if protein is None:
        return _missing_protein(service, identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    if not sequence:
        return unavailable(
            "protein.interaction_hypothesis",
            "an interaction hypothesis needs a sequence and none is stored",
        )
    if not any((partner_sequence, ligand_smiles, ligand_ccd)):
        return failed(
            "protein.interaction_hypothesis",
            "a partner sequence or one ligand (SMILES or CCD code) is required",
            claim_class=ClaimClass.MODEL_PREDICTION,
        )
    polymers = [ComplexPolymer(molecule_type="protein", sequence=sequence, id="A")]
    if partner_sequence:
        polymers.append(ComplexPolymer(molecule_type="protein", sequence=partner_sequence, id="B"))
    ligands: list[Any] = []
    if ligand_smiles or ligand_ccd:
        ligands.append(
            ComplexLigand(
                smiles=ligand_smiles,
                ccd=ligand_ccd,
                predict_affinity=predict_affinity,
            )
        )
    request = ComplexRequest(
        polymers=polymers,
        ligands=ligands,
        diffusion_samples=diffusion_samples,
    )
    try:
        result = gateway.predict_complex(request)
    except EnzymeXError as exc:
        return unavailable(
            "protein.interaction_hypothesis",
            f"{nim_key} is not available for this request: {exc}",
            hints=["a complex hypothesis needs a configured, licensed Boltz-2 deployment"],
            parameters={"nim_key": nim_key, "scope": resolved_scope.value},
        )
    envelope = getattr(result, "envelope", None)
    affinities = getattr(result, "affinities", {}) or {}
    structures = getattr(result, "structures", []) or []
    artifacts = [
        {
            "kind": artifact.kind,
            "uri": artifact.path,
            "checksum": artifact.sha256,
            "sha256": artifact.sha256,
            "size_bytes": artifact.size_bytes,
            "media_type": artifact.media_type,
            "description": f"{artifact.model_key} {artifact.kind}",
        }
        for artifact in (envelope.artifacts if envelope else [])
    ]
    return outcome(
        "protein.interaction_hypothesis",
        result={
            "protein_id": protein.id,
            "sequence_sha256": sequence_sha256(sequence),
            "scope": resolved_scope.value,
            "scope_note": material_claim_note(
                "oligomer"
                if resolved_scope is InteractionScope.SOLUBLE_SUBSTRATE_BINDING
                else "polymer"
                if resolved_scope is InteractionScope.POLYMER_SURFACE_ASSOCIATION
                else None
            ),
            "partner_supplied": bool(partner_sequence),
            "ligand_supplied": bool(ligand_smiles or ligand_ccd),
            "affinities": {
                key: {**value.model_dump(mode="json"), "is_measured": False}
                for key, value in affinities.items()
            },
            "structure_count": len(structures),
            "nim_key": nim_key,
            "evidence_class": (
                envelope.evidence_class.value
                if envelope is not None
                else "computational_prediction"
            ),
            "deployment": (envelope.deployment.to_dict() if envelope is not None else None),
        },
        parameters={
            "nim_key": nim_key,
            "scope": resolved_scope.value,
            "diffusion_samples": diffusion_samples,
            "predict_affinity": predict_affinity,
        },
        software={"gateway": "enzyme-x.model_zoo.gateway"},
        artifacts=artifacts,
        warnings=list(envelope.warnings) if envelope is not None else [],
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[protein.id, nim_key],
        limitations=[
            *interpretation_limits(resolved_scope),
            "the result is a hypothesis about a pose, not an assay",
            "soluble substrate binding, polymer degradation and protein-protein interaction "
            "are three different observations",
        ],
    )


def storage_root(service: Any) -> Path:
    """Where this service keeps structure artifacts (for reporting, not for writing)."""
    return Path(service.settings.structures_dir)


__all__ = [
    "CURATED_ANNOTATION_KEYS",
    "compute_descriptors",
    "compute_structural_features",
    "embedding_coverage",
    "experimental_assay_context",
    "fetch_structure",
    "generate_embeddings",
    "list_embedding_models",
    "list_structures",
    "predict_interaction_hypothesis",
    "predict_structure_hypothesis",
    "resolve_protein",
    "resolve_structure_file",
    "retrieve_sequence_and_annotation",
    "storage_root",
]
