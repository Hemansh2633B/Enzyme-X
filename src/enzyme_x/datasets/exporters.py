"""Dataset exporters (CSV/JSON) with checksums.

Exports stream rows from the database instead of loading whole tables into
memory, and preserve original measurement values/units, oligomer-only
flags, and evidence classifications verbatim.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.database.models import (
    DataProvenance,
    EvidenceClaim,
    Experiment,
    Organism,
    Protein,
    Publication,
    Substrate,
)
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

TABLES = ("proteins", "publications", "experiments", "evidence", "organisms", "substrates")


def _checksum_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protein_row(protein: Protein) -> dict[str, Any]:
    organism = protein.organism
    substrate_labels = []
    for assoc in protein.associations or []:
        sub = assoc.substrate
        if sub is not None:
            label = sub.abbreviation or sub.name
            if assoc.oligomer_only:
                label = f"{label} (oligomer-only)"
            substrate_labels.append(label)
    return {
        "id": protein.id,
        "name": protein.name,
        "synonyms": ";".join(protein.synonyms or []),
        "sequence": protein.sequence,
        "sequence_length": protein.sequence_length,
        "sequence_md5": protein.sequence_md5,
        "uniprot_accession": protein.uniprot_accession,
        "uniprot_id": protein.uniprot_id,
        "accessions": ";".join(protein.accessions or []),
        "gene_names": ";".join(protein.gene_names or []),
        "ec_numbers": ";".join(protein.ec_numbers or []),
        "protein_family": protein.protein_family,
        "organism": organism.scientific_name if organism else None,
        "ncbi_taxonomy_id": organism.ncbi_taxonomy_id if organism else None,
        "strain_identifier": protein.strain_identifier,
        "substrates": ";".join(substrate_labels),
        "verified": protein.verified,
        "source": protein.source,
        "source_id": protein.source_id,
        "source_url": protein.source_url,
        "publications_count": len(protein.publications or []),
    }


def _publication_row(pub: Publication) -> dict[str, Any]:
    return {
        "id": pub.id,
        "doi": pub.doi,
        "pmid": pub.pmid,
        "pmcid": pub.pmcid,
        "title": pub.title,
        "authors": "; ".join(pub.authors or []),
        "journal": pub.journal,
        "publication_year": pub.publication_year,
        "publication_type": pub.publication_type,
        "is_open_access": pub.is_open_access,
        "abstract": pub.abstract,
        "source": pub.source,
        "source_id": pub.source_id,
    }


def _experiment_row(exp: Experiment) -> dict[str, Any]:
    protein = exp.protein
    publication = exp.publication
    substrate = exp.substrate
    return {
        "id": exp.id,
        "protein_id": exp.protein_id,
        "protein_name": protein.name if protein else None,
        "protein_uniprot_accession": protein.uniprot_accession if protein else None,
        "publication_id": exp.publication_id,
        "publication_doi": publication.doi if publication else None,
        "substrate": (substrate.abbreviation or substrate.name) if substrate else exp.material_name,
        "material_name": exp.material_name,
        "material_category": exp.material_category,
        "endpoint": exp.endpoint,
        "value": exp.value,
        "value_text": exp.value_text,
        "unit": exp.unit,
        "normalized_value": exp.normalized_value,
        "normalized_unit": exp.normalized_unit,
        "temperature_c": exp.temperature_c,
        "ph": exp.ph,
        "duration_value": exp.duration_value,
        "duration_unit": exp.duration_unit,
        "enzyme_concentration_value": exp.enzyme_concentration_value,
        "assay_method": exp.assay_method,
        "degradation_products": ";".join(exp.degradation_products or []),
        "evidence_status": exp.evidence_status,
        "evidence_type": exp.evidence_type,
        "source": exp.source,
        "source_record_id": exp.source_record_id,
        "dataset_version": exp.dataset_version,
    }


def _evidence_row(claim: EvidenceClaim) -> dict[str, Any]:
    return {
        "id": claim.id,
        "claim_id": claim.claim_id,
        "protein_id": claim.protein_id,
        "publication_id": claim.publication_id,
        "claim_type": claim.claim_type,
        "substrate": claim.substrate_name,
        "evidence_type": claim.evidence_type,
        "experimental_validation": claim.experimental_validation,
        "extraction_method": claim.extraction_method,
        "review_status": claim.review_status,
        "content": json.dumps(claim.content or {}, sort_keys=True),
        "extracted_text": claim.extracted_text,
        "source_location": json.dumps(claim.source_location or {}, sort_keys=True),
        "source_database": claim.source_database,
        "source_record_id": claim.source_record_id,
        "source_url": claim.source_url,
        "extracted_at": claim.extracted_at.isoformat() if claim.extracted_at else None,
    }


def iter_rows(session: Session, table: str) -> Iterator[dict[str, Any]]:
    """Yield export rows for ``table`` one at a time."""
    if table == "proteins":
        for protein in session.query(Protein).yield_per(200):
            yield _protein_row(protein)
    elif table == "publications":
        for pub in session.query(Publication).yield_per(200):
            yield _publication_row(pub)
    elif table == "experiments":
        for exp in session.query(Experiment).yield_per(200):
            yield _experiment_row(exp)
    elif table == "evidence":
        for claim in session.query(EvidenceClaim).yield_per(200):
            yield _evidence_row(claim)
    elif table == "organisms":
        for org in session.query(Organism).yield_per(200):
            yield {
                "id": org.id,
                "scientific_name": org.scientific_name,
                "ncbi_taxonomy_id": org.ncbi_taxonomy_id,
                "domain": org.domain,
                "kingdom": org.kingdom,
                "phylum": org.phylum,
                "lineage": ";".join(org.lineage or []),
            }
    elif table == "substrates":
        for sub in session.query(Substrate).yield_per(200):
            yield {
                "id": sub.id,
                "name": sub.name,
                "abbreviation": sub.abbreviation,
                "material_category": sub.material_category,
                "source": sub.source,
            }
    else:
        raise DataValidationError(f"unknown export table {table!r}; expected one of {TABLES}")


def export_table_json(session: Session, table: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("[\n")
        first = True
        for row in iter_rows(session, table):
            if not first:
                handle.write(",\n")
            first = False
            handle.write(json.dumps(row, default=str))
        handle.write("\n]\n")
    return output_path


def export_table_csv(session: Session, table: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_iter = iter_rows(session, table)
    first_row = next(rows_iter, None)
    fieldnames = list(first_row.keys()) if first_row is not None else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            if first_row is not None:
                writer.writerow(first_row)
            for row in rows_iter:
                writer.writerow(row)
    return output_path


def export_experiments_dataframe(session: Session) -> pd.DataFrame:
    import pandas as pd  # lazy: keeps CLI startup off pandas

    rows = list(iter_rows(session, "experiments"))
    return pd.DataFrame(rows)


def export_dataset(
    session: Session,
    *,
    table: str = "experiments",
    format: str = "csv",
    output_path: Path | None = None,
    settings_data_dir: Path | None = None,
) -> dict[str, Any]:
    """Export ``table`` (or ``all``) to CSV/JSON. Returns metadata+checksum."""
    fmt = format.lower()
    if fmt not in {"csv", "json"}:
        raise DataValidationError(f"unsupported export format {format!r}; use csv or json")
    tables = list(TABLES) if table == "all" else [table]
    for t in tables:
        if t not in TABLES:
            raise DataValidationError(
                f"unknown export table {t!r}; expected one of {TABLES + ('all',)}"
            )

    outputs: list[dict[str, Any]] = []
    for t in tables:
        if output_path is not None and len(tables) == 1:
            destination = Path(output_path)
        else:
            base = Path(settings_data_dir) if settings_data_dir else Path("data/datasets")
            suffix = "json" if fmt == "json" else "csv"
            destination = base / f"enzymex_{t}.{suffix}"
        if fmt == "json":
            export_table_json(session, t, destination)
        else:
            export_table_csv(session, t, destination)
        outputs.append(
            {
                "table": t,
                "path": str(destination),
                "format": fmt,
                "checksum_sha256": _checksum_file(destination),
                "bytes": destination.stat().st_size,
            }
        )
    logger.info("dataset export complete: %s", outputs)
    return {"format": fmt, "table": table, "files": outputs}


def provenance_rows(session: Session, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
    rows: Iterable[DataProvenance] = session.query(DataProvenance).filter(
        DataProvenance.entity_type == entity_type,
        DataProvenance.entity_id == entity_id,
    )
    return [
        {
            "source_name": r.source_name,
            "source_record_id": r.source_record_id,
            "source_url": r.source_url,
            "retrieved_at": r.retrieved_at.isoformat() if r.retrieved_at else None,
            "transformation_version": r.transformation_version,
            "dataset_version": r.dataset_version,
            "content_checksum": r.content_checksum,
        }
        for r in rows
    ]


def rows_to_csv_text(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()
