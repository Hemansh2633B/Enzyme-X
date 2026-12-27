"""Dataset quality audit (Phase 2).

Counts what is actually present — PET polymer observations, proteins,
publications, digitised/categorical/unaccompanied measurements, and
condition-feature missingness — without ever inventing a value. Safe to run
on an empty database and on parsed record lists (e.g. the official PAZy
v4.2 example fixture) so the audit itself is testable offline.

``evidence_class`` of every count is EXPERIMENTAL (stored measurements) —
this module never counts predictions as observations.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.database.models import Experiment
from enzyme_x.prediction.targets.registry import TARGET_REGISTRY, map_endpoint

_CONDITION_FIELDS = (
    "temperature_c",
    "ph",
    "duration_value",
    "enzyme_concentration_value",
)


def _substrate_abbreviation(row: Any) -> str | None:
    abbr = getattr(row, "substrate_abbreviation", None)
    if abbr:
        return str(abbr)
    substrate = getattr(row, "substrate", None)
    if substrate is not None and getattr(substrate, "abbreviation", None):
        return str(substrate.abbreviation)
    props = getattr(row, "substrate_properties", None) or {}
    if isinstance(props, dict):
        for key in ("abbreviation", "substrate_abbreviation"):
            if props.get(key):
                return str(props[key])
    material_name = str(getattr(row, "material_name", None) or "")
    if "PET" in material_name.upper().split():
        return "PET"
    return None


def summarize_experiments(rows: list[Any]) -> dict[str, Any]:
    """Summarize experiment rows/records (duck-typed) without mutating them."""
    by_category: Counter[str] = Counter()
    by_endpoint: Counter[str] = Counter()
    target_eligible: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    digitized = 0
    categorical_only = 0
    with_uncertainty = 0
    numeric_values = 0
    proteins: set[str] = set()
    publications: set[str] = set()
    for row in rows:
        category = str(
            getattr(getattr(row, "material_category", "unknown"), "value", None)
            or getattr(row, "material_category", "unknown")
        )
        by_category[category] += 1
        endpoint = str(getattr(row, "endpoint", "") or "")
        by_endpoint[endpoint] += 1
        if getattr(row, "value", None) is not None:
            numeric_values += 1
        elif getattr(row, "value_text", None) or getattr(row, "categorical_result", None):
            categorical_only += 1
        if getattr(row, "value_is_digitized", None):
            digitized += 1
        if getattr(row, "uncertainty_value", None) is not None:
            with_uncertainty += 1
        for field in _CONDITION_FIELDS:
            if getattr(row, field, None) is None:
                missing[field] += 1
        props = getattr(row, "substrate_properties", None) or {}
        if not (isinstance(props, dict) and props.get("crystallinity_percent") is not None):
            missing["crystallinity_percent"] += 1
        if not (isinstance(props, dict) and props.get("mw_value") is not None):
            missing["mw_value"] += 1
        protein_key = (
            getattr(row, "protein_uniprot_accession", None)
            or getattr(row, "protein_source_id", None)
            or getattr(row, "protein_id", None)
        )
        if protein_key:
            proteins.add(str(protein_key))
        doi = getattr(row, "publication_doi", None)
        if not doi:
            pub = getattr(row, "publication", None)
            doi = getattr(pub, "doi", None) if pub is not None else None
        if doi:
            publications.add(str(doi))
        target, _reason = map_endpoint(
            endpoint,
            substrate_abbreviation=_substrate_abbreviation(row),
            material_category=category,
        )
        if target is not None:
            target_eligible[target.id] += 1
    total = len(rows)
    return {
        "evidence_class": "experimental",
        "total_experiments": total,
        "numeric_values": numeric_values,
        "categorical_or_text_only": categorical_only,
        "digitized_values": digitized,
        "measurements_with_uncertainty": with_uncertainty,
        "distinct_proteins": len(proteins),
        "distinct_publications": len(publications),
        "by_material_category": dict(by_category),
        "by_endpoint": dict(by_endpoint.most_common(50)),
        "polymer_target_eligible": {
            target_id: target_eligible.get(target_id, 0) for target_id in TARGET_REGISTRY
        },
        "condition_missingness": {
            field: {
                "missing": missing.get(field, 0),
                "missing_fraction": (missing.get(field, 0) / total) if total else None,
            }
            for field in (*_CONDITION_FIELDS, "crystallinity_percent", "mw_value")
        },
        "note": (
            "Counts describe stored experimental records only. Missing "
            "conditions are reported as missing — never imputed here."
        ),
    }


def audit_database(session: Session) -> dict[str, Any]:
    """Audit every experiment currently stored in the database."""
    rows = list(session.query(Experiment).all())
    summary = summarize_experiments(rows)
    summary["source"] = "database:experiments"
    return summary
