"""Schema mapping (§15): explicit aliases, ambiguity surfaced, never guessed units."""

from __future__ import annotations

from typing import Any

CANONICAL_FIELDS = [
    "protein_accession",
    "protein_source_id",
    "protein_name",
    "protein_sequence",
    "substrate",
    "material_category",
    "endpoint",
    "value",
    "value_text",
    "unit",
    "temperature_c",
    "ph",
    "duration_value",
    "duration_unit",
    "enzyme_concentration_value",
    "enzyme_concentration_unit",
    "substrate_concentration_value",
    "substrate_concentration_unit",
    "assay_method",
    "publication_doi",
    "publication_title",
    "replicate_id",
]

ALIASES: dict[str, list[str]] = {
    "protein_accession": [
        "protein_accession",
        "accession",
        "uniprot_accession",
        "uniprot",
        "protein_id",
        "enzyme_accession",
    ],
    "protein_source_id": ["protein_source_id", "source_id", "pazy_id", "protein_database_id"],
    "protein_name": ["protein_name", "enzyme_name", "protein", "enzyme"],
    "protein_sequence": ["protein_sequence", "sequence", "amino_acid_sequence", "seq"],
    "substrate": ["substrate", "substrate_name", "polymer", "material", "substrate_abbreviation"],
    "material_category": ["material_category", "material_type", "substrate_type"],
    "endpoint": [
        "endpoint",
        "endpoint",
        "measurement",
        "measurement_endpoint",
        "assay_endpoint",
        "metric",
    ],
    "value": ["value", "measurement_value", "result", "activity", "reported_value"],
    "value_text": ["value_text", "reported_text", "raw_value", "original_value"],
    "unit": ["unit", "units", "measurement_unit", "reported_unit"],
    "temperature_c": [
        "temperature_c",
        "temperature",
        "reaction_temperature",
        "assay_temperature",
        "temp_c",
    ],
    "ph": ["ph", "p_h", "reaction_ph"],
    "duration_value": ["duration_value", "duration", "reaction_time", "incubation_time", "time"],
    "duration_unit": ["duration_unit", "duration_units", "time_unit"],
    "enzyme_concentration_value": [
        "enzyme_concentration_value",
        "enzyme_concentration",
        "enzyme_loading",
        "enzyme_dose",
    ],
    "enzyme_concentration_unit": ["enzyme_concentration_unit", "enzyme_concentration_units"],
    "substrate_concentration_value": [
        "substrate_concentration_value",
        "substrate_concentration",
        "substrate_loading",
    ],
    "substrate_concentration_unit": [
        "substrate_concentration_unit",
        "substrate_concentration_units",
    ],
    "assay_method": ["assay_method", "method", "analytical_method", "assay"],
    "publication_doi": ["publication_doi", "doi", "paper_doi"],
    "publication_title": ["publication_title", "paper_title", "reference_title", "title"],
    "replicate_id": ["replicate_id", "replicate", "sample_id", "record_id"],
}

REQUIRED_FIELDS = ["endpoint", "value"]


def _norm(name: str) -> str:
    return "_".join(str(name).strip().lower().replace(" ", "_").replace("-", "_").split("_"))


def propose_mapping(fields: list[str]) -> dict[str, Any]:
    """Propose canonical -> source column; report ambiguities explicitly."""
    by_norm: dict[str, list[str]] = {}
    for field in fields:
        by_norm.setdefault(_norm(field), []).append(field)
    mapping: dict[str, str] = {}
    ambiguous: list[dict[str, Any]] = []
    used: set[str] = set()
    for canonical in CANONICAL_FIELDS:
        candidates: list[str] = []
        for alias in ALIASES[canonical]:
            for actual in by_norm.get(_norm(alias), []):
                if actual not in candidates:
                    candidates.append(actual)
        candidates = [c for c in candidates if c not in used]
        if len(candidates) == 1:
            mapping[canonical] = candidates[0]
            used.add(candidates[0])
        elif len(candidates) > 1:
            ambiguous.append({"canonical": canonical, "candidates": candidates})
    unmapped = [f for f in fields if f not in used]
    missing_required = [f for f in REQUIRED_FIELDS if f not in mapping]
    return {
        "mapping": mapping,
        "ambiguous": ambiguous,
        "unmapped_columns": unmapped,
        "missing_required": missing_required,
        "identity_field_present": any(
            f in mapping for f in ("protein_accession", "protein_source_id", "protein_name")
        ),
    }


def apply_mapping(rows: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        mapped: dict[str, Any] = {}
        for canonical, source in mapping.items():
            mapped[canonical] = row.get(source)
        out.append(mapped)
    return out


def merge_mapping(proposed: dict[str, str], explicit: dict[str, str] | None) -> dict[str, str]:
    merged = dict(proposed)
    for canonical, source in (explicit or {}).items():
        if canonical not in CANONICAL_FIELDS:
            raise ValueError(f"unknown canonical field {canonical!r}")
        merged[canonical] = source
    return merged
