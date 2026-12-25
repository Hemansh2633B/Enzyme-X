"""PAZy assay-dataset importer.

PAZy distributes assay-level experimental activity tables separately from
the REST API as a versioned gzipped JSON download::

    https://www.pazy.eu/downloads/pazy_polymer_assays.json.gz

Discovered and validated against the live Activities page and empty/example
templates (schema version 4.2, generated 27 Oct 2026, 639 protein records,
7740 assays at discovery time). The file schema is::

    {
      "schema_version": "4.2",
      "records": [
        {
          "protein_id": <int PAZy id>,
          "synonyms": [<str>, ...],
          "literature_doi": <str|null>,
          "assays": [
            {
              "material": {...},
              "conditions": {...},
              "degradation_chemistry": {...},
              "detection_methods": [...],
              "measurements": [{"endpoint": ..., "value": ..., "unit": ...}],
              "evidence": {...}
            }
          ]
        }
      ]
    }

Field names vary slightly between dataset versions, so parsing is tolerant:
unknown fields are preserved in ``raw_payload``/``conditions`` rather than
dropped. Original reported values and units are preserved verbatim;
``normalized_*`` fields stay NULL (Phase 1 performs no unit conversion).
Missing conditions stay NULL — never guessed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from enzyme_x.core.enums import EvidenceStatus, EvidenceType, MaterialCategory
from enzyme_x.core.identifiers import content_checksum, normalize_doi
from enzyme_x.core.schemas import ExperimentRecord, SourceLocation
from enzyme_x.datasets.validation import ValidationReport, validate_experiment_records
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

PAZY_ASSAY_DATASET_URL = "https://www.pazy.eu/downloads/pazy_polymer_assays.json.gz"
PAZY_ASSAY_FILENAME = "pazy_polymer_assays.json.gz"


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    return None


def _material_category(material: dict[str, Any]) -> MaterialCategory:
    category = _first(material, "material_category", "category", "form", "material_form")
    if category:
        return MaterialCategory.from_label(category)
    text = " ".join(
        str(material.get(k, "")) for k in ("name", "material", "substrate", "description")
    ).lower()
    if "oligomer" in text or "bhET".lower() in text or "mhet" in text:
        return MaterialCategory.OLIGOMER
    if "film" in text or "powder" in text or "polymer" in text:
        return MaterialCategory.POLYMER
    return MaterialCategory.UNKNOWN


def parse_pazy_assay_payload(
    payload: Any,
    *,
    dataset_version: str | None = None,
    source_url: str = PAZY_ASSAY_DATASET_URL,
) -> tuple[list[ExperimentRecord], dict[str, Any]]:
    """Parse a PAZy assay payload into experiment records + metadata.

    Returns ``(experiments, metadata)`` where metadata carries the dataset
    schema version, record/assay counts, and per-record raw structure needed
    to store provenance. If the payload shape is not recognized, raises
    ``ValueError`` — callers preserve the original file and report the issue
    instead of guessing.
    """
    if isinstance(payload, dict):
        version = dataset_version or payload.get("schema_version") or payload.get("version")
        if not any(k in payload for k in ("records", "proteins", "data", "assays")):
            raise ValueError(
                "unrecognized PAZy assay payload: expected a top-level "
                "'records' list (schema v4.2) or a bare list"
            )
        records_raw = payload.get("records") or payload.get("proteins") or payload.get("data") or []
        generated_at = payload.get("generated_at") or payload.get("generatedAt")
    elif isinstance(payload, list):
        version = dataset_version
        records_raw = payload
        generated_at = None
    else:
        raise ValueError(f"unsupported PAZy assay payload type: {type(payload).__name__}")

    if not isinstance(records_raw, list):
        raise ValueError("PAZy assay payload 'records' is not a list")

    experiments: list[ExperimentRecord] = []
    assay_count = 0
    for record in records_raw:
        if not isinstance(record, dict):
            continue
        protein_id = _first(record, "protein_id", "proteinId", "id", "pazy_id")
        synonyms = record.get("synonyms") or []
        literature_doi = normalize_doi(_first(record, "literature_doi", "doi", "publication_doi"))
        assays = record.get("assays") or record.get("experiments") or []
        for assay_index, assay in enumerate(assays):
            if not isinstance(assay, dict):
                continue
            assay_count += 1
            material_raw = assay.get("material")
            material: dict[str, Any] = material_raw if isinstance(material_raw, dict) else {}
            material_name = _first(
                material, "name", "material", "substrate", "substrate_name", "polymer"
            )
            substrate_abbr = _first(material, "abbreviation", "substrate_abbreviation", "symbol")
            if not substrate_abbr and material_name:
                known = {
                    "PET": "PET",
                    "polyethylene terephthalate": "PET",
                    "PEF": "PEF",
                    "polyethylene furanoate": "PEF",
                    "PLA": "PLA",
                    "PBAT": "PBAT",
                    "PBS": "PBS",
                    "PHA": "PHA",
                    "PUR": "PUR",
                }
                substrate_abbr = known.get(str(material_name).strip().lower())
            conditions_raw = assay.get("conditions")
            conditions: dict[str, Any] = conditions_raw if isinstance(conditions_raw, dict) else {}
            chemistry_raw = assay.get("degradation_chemistry")
            chemistry: dict[str, Any] = chemistry_raw if isinstance(chemistry_raw, dict) else {}
            products_raw = chemistry.get("products") or chemistry.get("degradation_products") or []
            if isinstance(products_raw, str):
                products = [products_raw]
            elif isinstance(products_raw, list):
                products = [str(p.get("name") if isinstance(p, dict) else p) for p in products_raw]
            else:
                products = []

            measurements = assay.get("measurements") or []
            if not measurements and (assay.get("endpoint") or assay.get("value")):
                measurements = [assay]
            for measurement_index, measurement in enumerate(measurements):
                if not isinstance(measurement, dict):
                    continue
                endpoint = _first(measurement, "endpoint", "measure", "property", "outcome", "name")
                if not endpoint:
                    continue
                value = _float_or_none(measurement.get("value"))
                value_text = None
                if value is None and measurement.get("value") not in (None, ""):
                    value_text = str(measurement["value"])
                source_record_id = content_checksum(
                    {
                        "protein_id": protein_id,
                        "assay_index": assay_index,
                        "measurement_index": measurement_index,
                        "endpoint": endpoint,
                        "material": material_name,
                        "value": measurement.get("value"),
                        "unit": measurement.get("unit"),
                    }
                )
                evidence_raw = assay.get("evidence")
                evidence: dict[str, Any] = evidence_raw if isinstance(evidence_raw, dict) else {}
                location = SourceLocation(
                    section=evidence.get("section"),
                    table=evidence.get("table"),
                    figure=evidence.get("figure"),
                    page=evidence.get("page"),
                    supplementary=evidence.get("supplementary"),
                    locator=evidence.get("location") or evidence.get("locator"),
                )
                experiments.append(
                    ExperimentRecord(
                        protein_source_id=str(protein_id) if protein_id is not None else None,
                        protein_name=_first(record, "name", "protein_name"),
                        publication_doi=literature_doi,
                        substrate_name=str(material_name) if material_name else None,
                        substrate_abbreviation=str(substrate_abbr).upper()
                        if substrate_abbr
                        else None,
                        material_name=str(material_name) if material_name else None,
                        material_category=_material_category(material),
                        endpoint=str(endpoint),
                        value=value,
                        value_text=value_text,
                        unit=str(measurement["unit"]) if measurement.get("unit") else None,
                        normalized_value=None,
                        normalized_unit=None,
                        temperature_c=_float_or_none(
                            _first(conditions, "temperature_c", "temperature", "temp_c")
                        ),
                        ph=_float_or_none(conditions.get("ph") or conditions.get("pH")),
                        duration_value=_float_or_none(
                            _first(conditions, "duration_value", "duration", "time")
                        ),
                        duration_unit=conditions.get("duration_unit")
                        or conditions.get("durationUnit"),
                        enzyme_concentration_value=_float_or_none(
                            _first(
                                conditions,
                                "enzyme_concentration_value",
                                "enzyme_concentration",
                            )
                        ),
                        enzyme_concentration_unit=conditions.get("enzyme_concentration_unit"),
                        substrate_properties={
                            k: v for k, v in material.items() if k not in ("name", "material")
                        },
                        assay_method=str(assay.get("detection_methods"))
                        if assay.get("detection_methods")
                        else measurement.get("method"),
                        conditions=dict(conditions),
                        degradation_products=products,
                        evidence_status=EvidenceStatus.EXPERIMENTAL,
                        evidence_type=EvidenceType.EXPERIMENTAL,
                        source_location=location,
                        limitations=evidence.get("limitations"),
                        source="pazy_assay",
                        source_record_id=source_record_id,
                        dataset_version=str(version) if version else None,
                        raw_payload={
                            "record": record,
                            "assay": assay,
                            "measurement": measurement,
                            "source_url": source_url,
                        },
                    )
                )
                if synonyms and experiments:
                    experiments[-1].raw_payload = {
                        **(experiments[-1].raw_payload or {}),
                        "synonyms": synonyms,
                    }
    metadata = {
        "schema_version": version,
        "generated_at": generated_at,
        "record_count": len(records_raw),
        "assay_count": assay_count,
        "measurement_count": len(experiments),
        "source_url": source_url,
    }
    return experiments, metadata


def load_pazy_assay_file(path: Path) -> tuple[Any, str]:
    """Load a (possibly gzipped) PAZy assay file. Returns (payload, sha256)."""
    raw = Path(path).read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if str(path).endswith(".gz") or raw[:2] == b"\x1f\x8b":
        try:
            decompressed = gzip.decompress(raw)
        except OSError as exc:
            raise ValueError(f"could not decompress PAZy assay gzip file {path}: {exc}") from exc
        payload = json.loads(decompressed.decode("utf-8"))
    else:
        payload = json.loads(raw.decode("utf-8"))
    return payload, checksum


class PAZyAssayImporter:
    """Imports a downloaded PAZy assay dataset into the research database."""

    def __init__(self, ingestion: Any) -> None:
        self.ingestion = ingestion

    def import_file(
        self, path: str | Path, *, source_url: str = PAZY_ASSAY_DATASET_URL
    ) -> dict[str, Any]:
        """Import ``path``; preserve the original file on parse failure.

        The original file is never modified or deleted. On failure the
        validation report describes the problem so a better parser can be
        supplied later via :func:`parse_pazy_assay_payload`.
        """
        file_path = Path(path)
        report = ValidationReport()
        payload, checksum = load_pazy_assay_file(file_path)
        try:
            experiments, metadata = parse_pazy_assay_payload(payload, source_url=source_url)
        except (ValueError, TypeError, KeyError) as exc:
            report.add_error(f"could not parse PAZy assay dataset {file_path}: {exc}")
            return {
                "status": "failed",
                "checksum": checksum,
                "path": str(file_path),
                "validation": report.as_dict(),
            }

        validation = validate_experiment_records(experiments)
        dataset_row, created = self.ingestion.register_dataset(
            name="PAZy polymer assays",
            source="pazy_assay",
            checksum=checksum,
            source_url=source_url,
            filename=file_path.name,
            version=str(metadata.get("schema_version")) if metadata.get("schema_version") else None,
            record_count=int(metadata.get("record_count") or 0),
            assay_count=int(metadata.get("assay_count") or 0),
            validation_report={
                **validation.as_dict(),
                "metadata": metadata,
                "warnings_sample": validation.warnings[:20],
            },
            local_path=str(file_path),
            commit=False,
        )
        summary = self.ingestion.ingest_experiments(experiments, commit=True)
        result = {
            "status": "completed",
            "dataset_id": dataset_row.id,
            "dataset_created": created,
            "checksum": checksum,
            "metadata": metadata,
            "validation": validation.as_dict(),
            "ingestion": summary.model_dump(),
        }
        logger.info("PAZy assay import complete: %s", result["ingestion"])
        return result
