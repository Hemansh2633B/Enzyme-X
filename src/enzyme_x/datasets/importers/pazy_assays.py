"""PAZy assay-dataset importer (schema-aware, PAZy v4.2).

PAZy distributes assay-level experimental activity tables separately from
the REST API as a versioned gzipped JSON download::

    https://www.pazy.eu/downloads/pazy_polymer_assays.json.gz

The parser is validated against the **official populated v4.2 example**
(``https://www.pazy.eu/downloads/pazy_polymer_assay_example_v4_2.json``) and
the official empty template, vendored as regression fixtures in
``tests/fixtures/pazy_assay_example_v4_2.json`` /
``tests/fixtures/pazy_assay_empty_template_v4_2.json``. The v4.2 data model::

    {
      "schema_version": "4.2",
      "records": [                      # or a single bare record object
        {
          "protein_id": <int>, "protein_name": <str>,
          "synonyms": [{"name": ..., "synonym_type": ...,
                        "source_doi": ..., "source_database": ...}],
          "literature_doi": <str|null>,
          "reference_role": <str|null>, "supporting_types": [<str>],
          "assays": [
            {
              "substrate": "PET", "is_representative": true,
              "representative_group": <str|null>,
              "material": {"reported_name": ..., "material_category": ...,
                           "polymer_architecture": ..., "form": ...,
                           "morphology": ..., "crystallinity_percent": ...,
                           "mw_value"/"mw_unit", "mn_value"/"mn_unit",
                           "dispersity_mw_mn", "supplier",
                           "thickness_value"/"thickness_unit",
                           "particle_size_value"/"particle_size_unit",
                           "surface_area_value"/"surface_area_unit",
                           "dimensions", "pretreatment",
                           "pretreatment_steps": [...]},
              "conditions": {"temperature_c": ..., "ph": ...,
                             "duration_value"/"duration_unit",
                             "enzyme_concentration_value"/"_unit",
                             "enzyme_amount_value"/"_unit",
                             "enzyme_preparation", "enzyme_features": [],
                             "substrate_amount_value"/"_unit",
                             "substrate_concentration_value"/"_unit",
                             "reaction_volume_value"/"_unit",
                             "agitation_mode", "agitation_speed_rpm",
                             "buffer", "additional_conditions": {...}},
              "degradation_chemistry": [{"reaction_type": ...,
                                          "bond_type": ...,
                                          "evidence_level": ...,
                                          "reported_description": ...,
                                          "evidence_source": ...,
                                          "evidence_location": ...}],
              "detection_methods": [{"method": ..., "role": ...}],
              "measurements": [{"metric_type": ..., "analyte": ...,
                                "value": ..., "unit": ..., "qualifier": ...,
                                "categorical_result": ...,
                                "reported_result": ...,
                                "uncertainty_value": ...,
                                "uncertainty_type": ...,
                                "replicate_n": ..., "replicate_n_reported": ...,
                                "value_is_digitized": ...}],
              "evidence": {"source": ..., "location": ...}
            }
          ]
        }
      ]
    }

Guarantees (Phase 1 scientific-data correction):

- The full original record/assay/measurement is preserved verbatim in
  ``raw_payload``; original values, units, qualifiers and categorical
  results are never altered. ``normalized_*`` stays NULL here (unit
  conversion happens later, recorded, in the prediction dataset builder).
- Endpoints are derived from ``metric_type`` + ``analyte`` and kept distinct:
  total soluble PET products, TPA release, MHET release and mass loss are
  different endpoints and are never merged (see :func:`derive_endpoint`).
- Material category comes from the explicit ``material_category`` field.
  The physical ``form`` (film/powder) is **not** a category and is never
  used to classify a material; a name-based heuristic is only a labelled
  fallback when the explicit field is absent.
- Unknown fields are preserved in the raw payload **and** reported as
  parser warnings (counted in the returned metadata) — never silently
  discarded.
- Missing conditions stay missing (NULL) — never guessed.
- Legacy (pre-v4.2 / simplified-fixture) shapes remain supported:
  ``endpoint``-keyed measurements, dict-shaped ``degradation_chemistry``
  with ``products``, string ``detection_methods``, ``material.name``.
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
PARSER_VERSION = "pazy-assay-v4.2-1"
SUPPORTED_SCHEMA_VERSIONS = ("4.2",)

_KNOWN_ABBREVIATIONS = {
    "pet": "PET",
    "polyethylene terephthalate": "PET",
    "pef": "PEF",
    "polyethylene furanoate": "PEF",
    "pla": "PLA",
    "pbat": "PBAT",
    "pbs": "PBS",
    "pha": "PHA",
    "pur": "PUR",
}

# Known field sets per object level (v4.2 + tolerated legacy aliases).
# Anything outside these sets is preserved in raw_payload and reported.
_KNOWN_FIELDS: dict[str, set[str]] = {
    "record": {
        "schema_version",
        "version",
        "generated_at",
        "generatedAt",
        "records",
        "proteins",
        "data",
        "protein_id",
        "proteinId",
        "id",
        "pazy_id",
        "protein_name",
        "name",
        "synonyms",
        "literature_doi",
        "doi",
        "publication_doi",
        "reference_role",
        "supporting_types",
        "assays",
        "experiments",
    },
    "synonym": {"name", "synonym_type", "source_doi", "source_database", "value"},
    "assay": {
        "substrate",
        "is_representative",
        "representative_group",
        "material",
        "conditions",
        "degradation_chemistry",
        "detection_methods",
        "measurements",
        "evidence",
        "endpoint",
        "value",
        "unit",
    },
    "material": {
        "reported_name",
        "name",
        "material",
        "substrate",
        "substrate_name",
        "polymer",
        "abbreviation",
        "substrate_abbreviation",
        "symbol",
        "material_category",
        "category",
        "material_form",
        "polymer_architecture",
        "degree_of_polymerization",
        "degree_of_polymerization_reported",
        "form",
        "morphology",
        "crystallinity_percent",
        "crystallinity",
        "mw_value",
        "mw_unit",
        "mn_value",
        "mn_unit",
        "dispersity_mw_mn",
        "molecular_weight_reported",
        "supplier",
        "thickness_value",
        "thickness_unit",
        "particle_size_value",
        "particle_size_unit",
        "surface_area_value",
        "surface_area_unit",
        "dimensions",
        "pretreatment",
        "pretreatment_steps",
        "description",
    },
    "pretreatment_step": {
        "step_order",
        "type",
        "description",
        "reagent",
        "concentration_value",
        "concentration_unit",
        "temperature_c",
        "duration_value",
        "duration_min_value",
        "duration_max_value",
        "duration_unit",
        "duration_reported",
    },
    "conditions": {
        "temperature_c",
        "temperature",
        "temp_c",
        "temperature_reported",
        "ph",
        "pH",
        "duration_value",
        "duration",
        "time",
        "duration_unit",
        "durationUnit",
        "enzyme_concentration_value",
        "enzyme_concentration",
        "enzyme_concentration_unit",
        "enzyme_amount_value",
        "enzyme_amount",
        "enzyme_amount_unit",
        "enzyme_preparation",
        "enzyme_features",
        "substrate_amount_value",
        "substrate_amount_unit",
        "substrate_concentration_value",
        "substrate_concentration",
        "substrate_concentration_unit",
        "substrate_loading_value",
        "substrate_loading",
        "substrate_loading_unit",
        "reaction_volume_value",
        "reaction_volume_unit",
        "agitation_mode",
        "agitation_speed_rpm",
        "buffer",
        "additional_conditions",
    },
    "chemistry": {
        "reaction_type",
        "bond_type",
        "evidence_level",
        "reported_description",
        "evidence_source",
        "evidence_location",
        "products",
        "degradation_products",
        "product",
        "name",
    },
    "detection_method": {"method", "role", "name"},
    "measurement": {
        "metric_type",
        "analyte",
        "endpoint",
        "measure",
        "property",
        "outcome",
        "name",
        "value",
        "unit",
        "qualifier",
        "categorical_result",
        "reported_result",
        "uncertainty_value",
        "uncertainty_type",
        "replicate_n",
        "replicate_n_reported",
        "value_is_digitized",
        "method",
    },
    "evidence": {
        "source",
        "location",
        "section",
        "table",
        "figure",
        "page",
        "supplementary",
        "locator",
        "limitations",
    },
}


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    fval = _float_or_none(value)
    return int(fval) if fval is not None else None


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _first(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    return None


def derive_endpoint(measurement: dict[str, Any]) -> str | None:
    """Derive the normalized endpoint for one PAZy measurement.

    Legacy ``endpoint``-keyed measurements keep their endpoint verbatim.
    PAZy v4.2 measurements use ``metric_type`` + ``analyte``; the analyte
    distinguishes total soluble products / TPA / MHET / mass loss, and those
    endpoints are **never** collapsed into one another. Ambiguous analytes
    (e.g. mentioning both TPA and MHET) stay generic so the downstream
    target registry rejects them instead of guessing.
    """
    legacy = _first(measurement, "endpoint", "measure", "property", "outcome", "name")
    if legacy:
        return str(legacy)
    metric_type = _str_or_none(measurement.get("metric_type"))
    analyte = _str_or_none(measurement.get("analyte"))
    if not metric_type and not analyte:
        return None
    text = f"{metric_type or ''} {analyte or ''}".lower()
    has_tpa = "tpa" in text or "terephthalic" in text
    has_mhet = "mhet" in text
    if "mass" in text and "loss" in text:
        return "mass_loss_percent"
    if has_tpa and not has_mhet:
        return "tpa_concentration"
    if has_mhet and not has_tpa:
        return "mhet_concentration"
    if "total soluble" in text:
        return "total_soluble_pet_products_concentration"
    if metric_type and analyte:
        return f"{metric_type}:{analyte}"
    return metric_type or analyte


def _material_category(material: dict[str, Any], warnings: list[str]) -> MaterialCategory:
    """Explicit ``material_category`` only; ``form`` is never a category."""
    explicit = _first(material, "material_category", "category")
    if explicit:
        return MaterialCategory.from_label(explicit)
    # Labelled fallback: infer only from the *name* text, and only to
    # oligomer/polymer when the text is unambiguous. Otherwise unknown.
    text = " ".join(
        str(material.get(k, ""))
        for k in ("reported_name", "name", "material", "substrate", "description")
    ).lower()
    if "oligomer" in text or "bhet" in text or "mhet" in text:
        warnings.append("material_category absent; inferred oligomer from material name")
        return MaterialCategory.OLIGOMER
    if "film" in text or "powder" in text or "polymer" in text:
        warnings.append("material_category absent; inferred polymer from material name")
        return MaterialCategory.POLYMER
    return MaterialCategory.UNKNOWN


def uniprot_accession_from_synonyms(synonyms: Any) -> str | None:
    """First UniProt accession among synonyms, when explicitly attributed.

    Only entries whose ``source_database`` mentions UniProt count —
    a bare name that merely *looks* like an accession is never promoted
    (accessions must be resolvable identifiers, not guesses).
    """
    if not isinstance(synonyms, list):
        return None
    for item in synonyms:
        if not isinstance(item, dict):
            continue
        db = str(item.get("source_database") or "").lower()
        if "uniprot" not in db:
            continue
        candidate = _str_or_none(item.get("name") or item.get("value"))
        if candidate:
            return candidate.strip().upper()
    return None


def _synonym_names(synonyms: Any) -> list[str]:
    names: list[str] = []
    if isinstance(synonyms, list):
        for item in synonyms:
            if isinstance(item, dict):
                name = _str_or_none(item.get("name") or item.get("value"))
            else:
                name = _str_or_none(item)
                name = str(item).strip() if isinstance(item, str) else None
            if name and name not in names:
                names.append(name)
    elif isinstance(synonyms, str) and synonyms.strip():
        names.append(synonyms.strip())
    return names


def _detection_method_text(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw or None
    if isinstance(raw, list):
        parts: list[str] = []
        for entry in raw:
            if isinstance(entry, dict):
                method = _str_or_none(entry.get("method") or entry.get("name"))
                role = _str_or_none(entry.get("role"))
                if method:
                    parts.append(f"{method} ({role})" if role else method)
            elif entry is not None:
                parts.append(str(entry))
        return "; ".join(parts) or None
    return str(raw)


def _chemistry_products(chemistry_raw: Any) -> list[str]:
    """Product names from legacy dict chemistry; v4.2 entries name none."""
    products: list[str] = []

    def collect(entry: Any) -> None:
        if isinstance(entry, dict):
            for key in ("products", "degradation_products"):
                vals = entry.get(key)
                if isinstance(vals, list):
                    for v in vals:
                        name = v.get("name") if isinstance(v, dict) else v
                        if name:
                            products.append(str(name))
                elif isinstance(vals, str) and vals:
                    products.append(vals)
            single = entry.get("product") or entry.get("name")
            if single and str(single) not in products:
                products.append(str(single))
        elif isinstance(entry, str) and entry:
            products.append(entry)

    if isinstance(chemistry_raw, list):
        for entry in chemistry_raw:
            collect(entry)
    elif isinstance(chemistry_raw, dict):
        collect(chemistry_raw)
    return products


def _note_unknown(level: str, payload: Any, unknown: dict[str, int], warnings: list[str]) -> None:
    if not isinstance(payload, dict):
        return
    known = _KNOWN_FIELDS.get(level, set())
    for key in payload:
        if key not in known:
            path = f"{level}.{key}"
            unknown[path] = unknown.get(path, 0) + 1
            if len(warnings) < 200:
                warnings.append(f"PAZy {path}: unsupported field preserved in raw payload")


def parse_pazy_assay_payload(
    payload: Any,
    *,
    dataset_version: str | None = None,
    source_url: str = PAZY_ASSAY_DATASET_URL,
) -> tuple[list[ExperimentRecord], dict[str, Any]]:
    """Parse a PAZy assay payload into experiment records + metadata.

    Returns ``(experiments, metadata)`` where metadata carries the dataset
    schema version, parser version, record/assay/measurement counts,
    unknown-field counts and parser warnings. If the payload shape is not
    recognized, raises ``ValueError`` — callers preserve the original file
    and report the issue instead of guessing.
    """
    if isinstance(payload, dict):
        version = dataset_version or payload.get("schema_version") or payload.get("version")
        if any(k in payload for k in ("records", "proteins", "data")):
            records_raw = (
                payload.get("records") or payload.get("proteins") or payload.get("data") or []
            )
        elif "assays" in payload or "experiments" in payload:
            # Official single-record example/template shape.
            records_raw = [payload]
        else:
            raise ValueError(
                "unrecognized PAZy assay payload: expected a top-level "
                "'records' list (schema v4.2), a bare record with 'assays', "
                "or a bare list"
            )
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
    warnings: list[str] = []
    unknown_fields: dict[str, int] = {}
    assay_count = 0
    skipped_empty_measurements = 0
    for record in records_raw:
        if not isinstance(record, dict):
            continue
        _note_unknown("record", record, unknown_fields, warnings)
        protein_id = _first(record, "protein_id", "proteinId", "id", "pazy_id")
        synonyms_raw = record.get("synonyms") or []
        if isinstance(synonyms_raw, list):
            for syn in synonyms_raw:
                _note_unknown("synonym", syn, unknown_fields, warnings)
        literature_doi = normalize_doi(_first(record, "literature_doi", "doi", "publication_doi"))
        reference_role = _str_or_none(record.get("reference_role"))
        supporting_types = (
            [str(s) for s in (record.get("supporting_types") or []) if s is not None]
            if isinstance(record.get("supporting_types"), list)
            else []
        )
        assays = record.get("assays") or record.get("experiments") or []
        for assay_index, assay in enumerate(assays):
            if not isinstance(assay, dict):
                continue
            assay_count += 1
            _note_unknown("assay", assay, unknown_fields, warnings)
            material_raw = assay.get("material")
            material: dict[str, Any] = material_raw if isinstance(material_raw, dict) else {}
            _note_unknown("material", material, unknown_fields, warnings)
            for step in material.get("pretreatment_steps") or []:
                _note_unknown("pretreatment_step", step, unknown_fields, warnings)

            # Substrate: assay-level "substrate" (v4.2) is authoritative;
            # fall back to material fields for legacy records.
            substrate_raw = assay.get("substrate")
            substrate_name: str | None = None
            substrate_abbr: str | None = None
            if isinstance(substrate_raw, dict):
                substrate_name = _str_or_none(
                    substrate_raw.get("name") or substrate_raw.get("reported_name")
                )
                substrate_abbr = _str_or_none(substrate_raw.get("abbreviation"))
            elif isinstance(substrate_raw, str) and substrate_raw.strip():
                substrate_name = substrate_raw.strip()
            material_name = _first(
                material, "reported_name", "name", "material", "substrate_name", "polymer"
            )
            if not substrate_name:
                substrate_name = _str_or_none(_first(material, "substrate", "name", "material"))
            if not substrate_abbr:
                substrate_abbr = _str_or_none(
                    _first(material, "abbreviation", "substrate_abbreviation", "symbol")
                )
            if not substrate_abbr and substrate_name:
                substrate_abbr = _KNOWN_ABBREVIATIONS.get(substrate_name.strip().lower())
            if not substrate_abbr and material_name:
                substrate_abbr = _KNOWN_ABBREVIATIONS.get(str(material_name).strip().lower())

            local_warnings: list[str] = []
            material_category = _material_category(material, local_warnings)
            warnings.extend(local_warnings)

            conditions_raw = assay.get("conditions")
            conditions: dict[str, Any] = conditions_raw if isinstance(conditions_raw, dict) else {}
            _note_unknown("conditions", conditions, unknown_fields, warnings)

            chemistry_raw = assay.get("degradation_chemistry")
            if isinstance(chemistry_raw, list):
                for entry in chemistry_raw:
                    _note_unknown("chemistry", entry, unknown_fields, warnings)
            elif isinstance(chemistry_raw, dict):
                _note_unknown("chemistry", chemistry_raw, unknown_fields, warnings)
            products = _chemistry_products(chemistry_raw)

            detection_raw = assay.get("detection_methods")
            if isinstance(detection_raw, list):
                for entry in detection_raw:
                    _note_unknown("detection_method", entry, unknown_fields, warnings)
            assay_method = _detection_method_text(detection_raw)

            evidence_raw = assay.get("evidence")
            evidence: dict[str, Any] = evidence_raw if isinstance(evidence_raw, dict) else {}
            _note_unknown("evidence", evidence, unknown_fields, warnings)
            location = SourceLocation(
                section=_str_or_none(evidence.get("section")),
                table=_str_or_none(evidence.get("table")),
                figure=_str_or_none(evidence.get("figure")),
                page=_int_or_none(evidence.get("page")),
                supplementary=_str_or_none(evidence.get("supplementary")),
                locator=_str_or_none(evidence.get("location") or evidence.get("locator")),
            )

            measurements = assay.get("measurements") or []
            if not measurements and (assay.get("endpoint") or assay.get("value")):
                measurements = [assay]
            for measurement_index, measurement in enumerate(measurements):
                if not isinstance(measurement, dict):
                    continue
                _note_unknown("measurement", measurement, unknown_fields, warnings)
                endpoint = derive_endpoint(measurement)
                if not endpoint:
                    # Fully-empty template rows (all fields null) are not
                    # observations; counted, not fabricated.
                    skipped_empty_measurements += 1
                    continue
                value = _float_or_none(measurement.get("value"))
                reported_result = _str_or_none(measurement.get("reported_result"))
                categorical_result = _str_or_none(measurement.get("categorical_result"))
                value_text = None
                if value is None and measurement.get("value") not in (None, ""):
                    value_text = str(measurement["value"])
                elif value is None:
                    # Categorical-only / censored results stay textual and
                    # are never converted to a numeric zero.
                    value_text = reported_result or categorical_result
                source_record_id = content_checksum(
                    {
                        "protein_id": protein_id,
                        "assay_index": assay_index,
                        "measurement_index": measurement_index,
                        "endpoint": endpoint,
                        "metric_type": measurement.get("metric_type"),
                        "analyte": measurement.get("analyte"),
                        "material": material_name,
                        "substrate": substrate_name,
                        "value": measurement.get("value"),
                        "unit": measurement.get("unit"),
                        "qualifier": measurement.get("qualifier"),
                        "categorical_result": categorical_result,
                        "uncertainty_value": measurement.get("uncertainty_value"),
                        "replicate_n": measurement.get("replicate_n"),
                        "value_is_digitized": measurement.get("value_is_digitized"),
                    }
                )
                experiments.append(
                    ExperimentRecord(
                        protein_uniprot_accession=uniprot_accession_from_synonyms(synonyms_raw),
                        protein_source_id=str(protein_id) if protein_id is not None else None,
                        protein_name=_str_or_none(_first(record, "protein_name", "name")),
                        publication_doi=literature_doi,
                        substrate_name=substrate_name or (_str_or_none(material_name)),
                        substrate_abbreviation=substrate_abbr.upper() if substrate_abbr else None,
                        material_name=_str_or_none(material_name) or substrate_name,
                        material_category=material_category,
                        endpoint=endpoint,
                        metric_type=_str_or_none(measurement.get("metric_type")),
                        analyte=_str_or_none(measurement.get("analyte")),
                        qualifier=_str_or_none(measurement.get("qualifier")),
                        categorical_result=categorical_result,
                        reported_result=reported_result,
                        uncertainty_value=_float_or_none(measurement.get("uncertainty_value")),
                        uncertainty_type=_str_or_none(measurement.get("uncertainty_type")),
                        replicate_n=_int_or_none(measurement.get("replicate_n")),
                        replicate_n_reported=_str_or_none(measurement.get("replicate_n_reported")),
                        value_is_digitized=(
                            measurement.get("value_is_digitized")
                            if isinstance(measurement.get("value_is_digitized"), bool)
                            else None
                        ),
                        reference_role=reference_role,
                        supporting_types=supporting_types,
                        is_representative=(
                            assay.get("is_representative")
                            if isinstance(assay.get("is_representative"), bool)
                            else None
                        ),
                        representative_group=_str_or_none(assay.get("representative_group")),
                        value=value,
                        value_text=value_text,
                        unit=_str_or_none(measurement.get("unit")),
                        normalized_value=None,
                        normalized_unit=None,
                        temperature_c=_float_or_none(
                            _first(conditions, "temperature_c", "temperature", "temp_c")
                        ),
                        ph=_float_or_none(conditions.get("ph") or conditions.get("pH")),
                        duration_value=_float_or_none(
                            _first(conditions, "duration_value", "duration", "time")
                        ),
                        duration_unit=_str_or_none(
                            conditions.get("duration_unit") or conditions.get("durationUnit")
                        ),
                        enzyme_concentration_value=_float_or_none(
                            _first(
                                conditions,
                                "enzyme_concentration_value",
                                "enzyme_concentration",
                            )
                        ),
                        enzyme_concentration_unit=_str_or_none(
                            conditions.get("enzyme_concentration_unit")
                        ),
                        substrate_properties=dict(material),
                        assay_method=assay_method or _str_or_none(measurement.get("method")),
                        conditions=dict(conditions),
                        degradation_products=products,
                        evidence_status=EvidenceStatus.EXPERIMENTAL,
                        evidence_type=EvidenceType.EXPERIMENTAL,
                        source_location=location,
                        limitations=_str_or_none(evidence.get("limitations")),
                        source="pazy_assay",
                        source_record_id=source_record_id,
                        dataset_version=str(version) if version else None,
                        raw_payload={
                            "record": record,
                            "assay": assay,
                            "measurement": measurement,
                            "synonyms": synonyms_raw,
                            "synonym_names": _synonym_names(synonyms_raw),
                            "source_url": source_url,
                            "parser_version": PARSER_VERSION,
                            "schema_version": str(version) if version else None,
                        },
                    )
                )
    metadata = {
        "schema_version": version,
        "parser_version": PARSER_VERSION,
        "generated_at": generated_at,
        "record_count": len(records_raw),
        "assay_count": assay_count,
        "measurement_count": len(experiments),
        "skipped_empty_measurements": skipped_empty_measurements,
        "unknown_fields": dict(sorted(unknown_fields.items())),
        "parser_warnings": warnings[:200],
        "parser_warning_count": len(warnings),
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
        for warning in metadata.get("parser_warnings") or []:
            validation.add_warning(str(warning))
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
