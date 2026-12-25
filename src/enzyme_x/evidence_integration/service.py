"""Evidence integration service (§§14-18).

Flow: upload (raw file preserved + checksum) -> preview (mapping proposal)
-> validate (identity/substrate/endpoint/unit/duplicate/contradiction
checks) -> human review -> promote (Phase 1 experiment rows; raw values
preserved) -> optional Phase 3 dataset rebuild + version change record.
Machine-imported records never become accepted truth automatically.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.enums import EvidenceImportStatus, EvidenceRecordStatus
from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.database.intelligence_models import (
    DatasetVersionChange,
    EvidenceImport,
    EvidenceImportRecord,
)
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.repositories import IntelligenceRepository
from enzyme_x.evidence_integration.mapping import apply_mapping, merge_mapping, propose_mapping
from enzyme_x.evidence_integration.parsers import detect_format, parse_table
from enzyme_x.prediction.data.units import convert as unit_convert
from enzyme_x.prediction.targets.registry import map_endpoint

IMPORTER_VERSION = "1.0.0"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "import"
    return cleaned[:200]


def create_import(
    session: Session,
    *,
    settings: Settings | None = None,
    filename: str,
    raw: bytes,
    source_name: str,
    source_url: str | None = None,
    license: str | None = None,
    doi: str | None = None,
    dataset_version: str | None = None,
    explicit_mapping: dict[str, str] | None = None,
) -> EvidenceImport:
    settings = settings or get_settings()
    if len(raw) > settings.max_import_bytes:
        from enzyme_x.core.exceptions import DataValidationError

        raise DataValidationError(
            f"import file is {len(raw)} bytes; limit is {settings.max_import_bytes} bytes"
        )
    fmt = detect_format(filename)
    fields, rows = parse_table(raw, fmt)
    proposal = propose_mapping(fields)
    mapping = merge_mapping(proposal["mapping"], explicit_mapping)
    checksum = hashlib.sha256(raw).hexdigest()

    import_row = EvidenceImport(
        source_name=source_name,
        source_url=source_url,
        original_filename=filename,
        license=license,
        doi=doi,
        dataset_version=dataset_version,
        file_checksum=checksum,
        importer_version=IMPORTER_VERSION,
        format=fmt,
        schema_mapping=mapping,
        detected_fields=fields,
        status=EvidenceImportStatus.PENDING_VALIDATION.value,
        report={
            "proposal": proposal,
            "row_count": len(rows),
            "ambiguous_mappings": proposal["ambiguous"],
            "missing_required": proposal["missing_required"],
            "unmapped_columns": proposal["unmapped_columns"],
        },
    )
    session.add(import_row)
    session.flush()

    # Preserve the original raw file separately; never delete source material.
    stored_dir = settings.data_dir / "evidence_imports" / import_row.id
    stored_dir.mkdir(parents=True, exist_ok=True)
    stored_path = stored_dir / _safe_filename(filename)
    stored_path.write_bytes(raw)
    import_row.stored_path = str(stored_path)

    mapped_rows = apply_mapping(rows, mapping)
    for index, (raw_row, mapped) in enumerate(zip(rows, mapped_rows, strict=True), start=1):
        session.add(
            EvidenceImportRecord(
                import_id=import_row.id,
                row_number=index,
                raw={
                    k: (str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v)
                    for k, v in raw_row.items()
                },
                mapped=mapped,
                status=EvidenceRecordStatus.PENDING_VALIDATION.value,
            )
        )
    session.commit()
    session.refresh(import_row)
    return import_row


def _resolve_protein(session: Session, mapped: dict[str, Any]) -> Protein | None:
    accession = mapped.get("protein_accession")
    if accession:
        protein = (
            session.query(Protein)
            .filter(Protein.uniprot_accession == str(accession).strip())
            .first()
            or session.query(Protein).filter(Protein.source_id == str(accession).strip()).first()
        )
        if protein is not None:
            return protein
    source_id = mapped.get("protein_source_id")
    if source_id:
        protein = session.query(Protein).filter(Protein.source_id == str(source_id).strip()).first()
        if protein is not None:
            return protein
    name = mapped.get("protein_name")
    if name:
        lowered = str(name).strip().lower()
        for candidate in session.query(Protein).all():
            names = {
                str(candidate.name or "").lower(),
                *(str(s).lower() for s in (candidate.synonyms or [])),
            }
            if lowered in names:
                return candidate
    return None


def _resolve_substrate(session: Session, mapped: dict[str, Any]) -> Substrate | None:
    name = str(mapped.get("substrate") or "").strip()
    if not name:
        return None
    for substrate in session.query(Substrate).all():
        if name.lower() in {
            str(substrate.name or "").lower(),
            str(substrate.abbreviation or "").lower(),
        }:
            return substrate
    upper = name.upper()
    for substrate in session.query(Substrate).all():
        if upper == str(substrate.abbreviation or "").upper():
            return substrate
    return None


def _resolve_publication(
    session: Session, mapped: dict[str, Any], default_doi: str | None
) -> Publication | None:
    doi = mapped.get("publication_doi") or default_doi
    if doi:
        doi_text = str(doi).strip().lower().removeprefix("https://doi.org/")
        pub = session.query(Publication).filter(Publication.doi == doi_text).first()
        if pub is not None:
            return pub
        title = mapped.get("publication_title") or f"Imported reference {doi_text}"
        pub = Publication(
            doi=doi_text,
            title=str(title)[:512],
            source="evidence_import",
        )
        session.add(pub)
        session.flush()
        return pub
    title = mapped.get("publication_title")
    if title:
        pub = session.query(Publication).filter(Publication.title == str(title)).first()
        if pub is not None:
            return pub
    return None


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_import(session: Session, import_id: str) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    import_row = repo.get_import(import_id)
    if import_row is None:
        raise NotFoundError("evidence_import", import_id)
    records = repo.import_records(import_id, limit=10000)
    counts: dict[str, int] = {}
    seen_in_file: set[tuple[Any, ...]] = set()
    for record in records:
        if record.experiment_id:
            continue
        mapped = record.mapped or {}
        issues: list[dict[str, Any]] = []

        def issue(code: str, message: str, severity: str = "error", _issues: list = issues) -> None:
            _issues.append({"code": code, "message": message, "severity": severity})

        protein = _resolve_protein(session, mapped)
        substrate = _resolve_substrate(session, mapped)
        publication = _resolve_publication(session, mapped, import_row.doi)
        record.protein_id = protein.id if protein else None
        record.substrate_id = substrate.id if substrate else None
        record.publication_id = publication.id if publication else None

        if protein is None:
            issue("unresolved_protein", "protein identity could not be resolved to a stored record")
        sequence = mapped.get("protein_sequence")
        if (
            protein is not None
            and sequence
            and protein.sequence
            and str(sequence).replace(" ", "").upper() != protein.sequence.replace(" ", "").upper()
        ):
            issue("sequence_mismatch", "provided sequence differs from stored protein sequence")
        if substrate is None:
            issue("unresolved_substrate", "substrate could not be resolved")
        if publication is None:
            issue("missing_publication", "no DOI or publication title resolves to a publication")

        raw_value = mapped.get("value")
        value = _float_or_none(raw_value)
        if raw_value not in (None, "") and value is None:
            issue("invalid_numeric_value", f"value {raw_value!r} is not numeric")
        target, target_reason = (None, "")
        if mapped.get("endpoint"):
            target, target_reason = map_endpoint(
                str(mapped.get("endpoint")),
                substrate_abbreviation=substrate.abbreviation if substrate else None,
                material_category=mapped.get("material_category"),
            )
            if target is None:
                issue("unmapped_endpoint", f"endpoint not mapped: {target_reason}")
        else:
            issue("missing_endpoint", "no measurement endpoint provided")
        if value is not None and target is not None:
            conversion = unit_convert(
                value,
                mapped.get("unit"),
                expected_dimension=target.dimension,
                expected_canonical_unit=target.canonical_unit,
            )
            if not conversion.ok:
                issue("incompatible_unit", f"unit {mapped.get('unit')!r}: {conversion.reason}")
        if value is not None and not mapped.get("unit"):
            issue("missing_unit", "numeric value without a unit")

        status = EvidenceRecordStatus.PENDING_REVIEW.value
        hard_codes = {
            "invalid_numeric_value",
            "unmapped_endpoint",
            "incompatible_unit",
            "missing_endpoint",
        }
        if any(i["code"] in hard_codes for i in issues):
            status = EvidenceRecordStatus.REJECTED.value
        elif any(
            i["code"]
            in {
                "unresolved_protein",
                "unresolved_substrate",
                "missing_publication",
                "missing_unit",
                "sequence_mismatch",
            }
            for i in issues
        ):
            status = EvidenceRecordStatus.INCOMPLETE.value

        identity = (
            record.protein_id,
            str(mapped.get("endpoint") or ""),
            value,
            str(mapped.get("unit") or ""),
            record.publication_id,
        )
        if identity in seen_in_file:
            status = EvidenceRecordStatus.DUPLICATE.value
            issue("duplicate_in_file", "identical record earlier in this import")
        seen_in_file.add(identity)
        if (
            status != EvidenceRecordStatus.REJECTED.value
            and protein is not None
            and value is not None
        ):
            duplicate = (
                session.query(Experiment)
                .filter(
                    Experiment.protein_id == protein.id,
                    Experiment.endpoint == str(mapped.get("endpoint")),
                    Experiment.value == value,
                    Experiment.unit == (str(mapped.get("unit")) if mapped.get("unit") else None),
                    Experiment.publication_id == record.publication_id,
                )
                .first()
            )
            if duplicate is not None:
                status = EvidenceRecordStatus.DUPLICATE.value
                issue("duplicate_of_experiment", f"matches experiment {duplicate.id}")
            else:
                # Contradiction advisory: same protein+endpoint, >50% different.
                for other in (
                    session.query(Experiment)
                    .filter(
                        Experiment.protein_id == protein.id,
                        Experiment.endpoint == str(mapped.get("endpoint")),
                    )
                    .all()
                ):
                    if other.value is None:
                        continue
                    scale = max(abs(value), abs(float(other.value)))
                    if scale and abs(value - float(other.value)) / scale > 0.5:
                        issue(
                            "contradicts_existing",
                            f"differs from experiment {other.id} ({other.value} {other.unit})",
                            severity="warning",
                        )
                        if status == EvidenceRecordStatus.PENDING_REVIEW.value:
                            status = EvidenceRecordStatus.CONTRADICTORY.value
                        break
        record.issues = issues
        record.status = status
        counts[status] = counts.get(status, 0) + 1

    import_row.status = EvidenceImportStatus.PENDING_REVIEW.value
    report = dict(import_row.report or {})
    report["validation_counts"] = counts
    report["validated_at"] = datetime.now(UTC).isoformat()
    import_row.report = report
    session.commit()
    return {"import_id": import_id, "counts": counts, "status": import_row.status}


def review_record(
    session: Session, record_id: str, *, action: str, reviewer: str, note: str = ""
) -> EvidenceImportRecord:
    record = IntelligenceRepository(session).get_import_record(record_id)
    if record is None:
        raise NotFoundError("evidence_import_record", record_id)
    if action == "accept":
        if record.status not in {
            EvidenceRecordStatus.PENDING_REVIEW.value,
            EvidenceRecordStatus.CONTRADICTORY.value,
        }:
            raise DataValidationError(
                "Only pending-review or contradictory records can be accepted.",
                {"record_id": record_id, "status": record.status},
            )
        record.status = EvidenceRecordStatus.ACCEPTED.value
    elif action == "reject":
        record.status = EvidenceRecordStatus.REJECTED.value
    else:
        raise DataValidationError("Unsupported review action.", {"action": action})
    suffix = f" [{action} by {reviewer}]" if reviewer else f" [{action}]"
    record.review_note = f"{record.review_note or ''}{note}{suffix}".strip()
    session.commit()
    session.refresh(record)
    return record


def promote_import(
    session: Session,
    import_id: str,
    *,
    settings: Settings | None = None,
    actor: str = "evidence_import",
    rebuild: bool = False,
) -> dict[str, Any]:
    repo = IntelligenceRepository(session)
    import_row = repo.get_import(import_id)
    if import_row is None:
        raise NotFoundError("evidence_import", import_id)
    settings = settings or get_settings()
    added: list[str] = []
    affected_targets: set[str] = set()
    for record in repo.import_records(import_id, limit=10000):
        if record.status != EvidenceRecordStatus.ACCEPTED.value or record.experiment_id:
            continue
        mapped = record.mapped or {}
        substrate = session.get(Substrate, record.substrate_id) if record.substrate_id else None
        target, _ = map_endpoint(
            str(mapped.get("endpoint") or ""),
            substrate_abbreviation=substrate.abbreviation if substrate else None,
            material_category=mapped.get("material_category"),
        )
        value = _float_or_none(mapped.get("value"))
        normalized_value = None
        normalized_unit = None
        if target is not None and value is not None:
            conversion = unit_convert(
                value,
                mapped.get("unit"),
                expected_dimension=target.dimension,
                expected_canonical_unit=target.canonical_unit,
            )
            if conversion.ok:
                normalized_value = conversion.normalized_value
                normalized_unit = target.canonical_unit
                affected_targets.add(target.id)
        conditions = {
            k: mapped.get(k)
            for k in (
                "temperature_c",
                "ph",
                "duration_value",
                "duration_unit",
                "enzyme_concentration_value",
                "enzyme_concentration_unit",
                "substrate_concentration_value",
                "substrate_concentration_unit",
            )
            if mapped.get(k) is not None
        }
        experiment = Experiment(
            protein_id=record.protein_id,
            substrate_id=record.substrate_id,
            publication_id=record.publication_id,
            material_category=str(mapped.get("material_category") or "unknown"),
            endpoint=str(mapped.get("endpoint")),
            value=value,
            value_text=str(mapped["value_text"]) if mapped.get("value_text") else None,
            unit=str(mapped["unit"]) if mapped.get("unit") else None,
            normalized_value=normalized_value,
            normalized_unit=normalized_unit,
            temperature_c=_float_or_none(mapped.get("temperature_c")),
            ph=_float_or_none(mapped.get("ph")),
            duration_value=_float_or_none(mapped.get("duration_value")),
            duration_unit=str(mapped["duration_unit"]) if mapped.get("duration_unit") else None,
            enzyme_concentration_value=_float_or_none(mapped.get("enzyme_concentration_value")),
            enzyme_concentration_unit=str(mapped["enzyme_concentration_unit"])
            if mapped.get("enzyme_concentration_unit")
            else None,
            assay_method=str(mapped["assay_method"]) if mapped.get("assay_method") else None,
            conditions={
                k: (float(v) if isinstance(v, str) and _float_or_none(v) is not None else v)
                for k, v in conditions.items()
            },
            limitations=(
                f"Imported via evidence import {import_id} row "
                f"{record.row_number}; promoted by {actor}."
            ),
            evidence_type="experimental",
            source=f"evidence_import:{import_id}",
            source_record_id=f"{import_id}:{record.row_number}",
            source_location={
                "import_id": import_id,
                "row_number": record.row_number,
                "raw": record.raw,
            },
        )
        session.add(experiment)
        session.flush()
        record.experiment_id = experiment.id
        added.append(experiment.id)
    session.flush()

    # Previous latest dataset per affected target (for the change record).
    from enzyme_x.database.repositories import PredictionRepository

    pred_repo = PredictionRepository(session)
    rebuild_results: dict[str, Any] = {}
    for target_key in sorted(affected_targets):
        previous = pred_repo.list_datasets(target_key, limit=1)
        previous_id = previous[0].id if previous else None
        new_dataset_id = None
        if rebuild:
            from enzyme_x.prediction.service import PredictionService

            built = PredictionService(session, settings=settings).build_dataset(target_key)
            new_dataset_id = built.get("id")
            rebuild_results[target_key] = {
                "status": built.get("status"),
                "dataset_id": new_dataset_id,
            }
        change = DatasetVersionChange(
            target_key=target_key,
            previous_dataset_id=previous_id,
            new_dataset_id=new_dataset_id,
            import_id=import_id,
            added_experiment_ids=added,
            approval_status="recorded",
            checksum=hashlib.sha256(("|".join(added)).encode()).hexdigest() if added else None,
            report={"actor": actor, "rebuild": rebuild_results.get(target_key, {})},
        )
        session.add(change)

    import_row.status = EvidenceImportStatus.PROMOTED.value
    report = dict(import_row.report or {})
    report["promoted_experiment_ids"] = added
    report["promoted_at"] = datetime.now(UTC).isoformat()
    import_row.report = report
    session.commit()
    return {
        "import_id": import_id,
        "status": import_row.status,
        "added_experiments": added,
        "affected_targets": sorted(affected_targets),
        "rebuild": rebuild_results,
    }


def diff_dataset_versions(
    session: Session, old_dataset_id: str, new_dataset_id: str
) -> dict[str, Any]:
    from enzyme_x.database.prediction_models import DatasetObservation, PredictionDataset

    old = session.get(PredictionDataset, old_dataset_id)
    new = session.get(PredictionDataset, new_dataset_id)
    if old is None:
        raise NotFoundError("prediction_dataset", old_dataset_id)
    if new is None:
        raise NotFoundError("prediction_dataset", new_dataset_id)

    def experiment_ids(dataset_id: str) -> set[str]:
        rows = (
            session.query(DatasetObservation)
            .filter(DatasetObservation.dataset_id == dataset_id)
            .all()
        )
        return {str(r.experiment_id) for r in rows if r.experiment_id}

    old_ids = experiment_ids(old.id)
    new_ids = experiment_ids(new.id)
    return {
        "old_dataset": {
            "id": old.id,
            "target_key": old.target_key,
            "version": old.version,
            "status": old.status,
            "observations": old.observation_count,
        },
        "new_dataset": {
            "id": new.id,
            "target_key": new.target_key,
            "version": new.version,
            "status": new.status,
            "observations": new.observation_count,
        },
        "added_experiment_ids": sorted(new_ids - old_ids),
        "removed_experiment_ids": sorted(old_ids - new_ids),
        "unchanged_count": len(old_ids & new_ids),
    }
