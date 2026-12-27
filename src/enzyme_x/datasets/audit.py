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


def _category_value(row: Any) -> str:
    return str(
        getattr(getattr(row, "material_category", "unknown"), "value", None)
        or getattr(row, "material_category", "unknown")
    )


def _protein_key(row: Any) -> str | None:
    key = (
        getattr(row, "protein_uniprot_accession", None)
        or getattr(row, "protein_source_id", None)
        or getattr(row, "protein_id", None)
    )
    if not key:
        protein = getattr(row, "protein", None)
        key = getattr(protein, "id", None) if protein is not None else None
    return str(key) if key else None


def _publication_key(row: Any) -> str | None:
    doi = getattr(row, "publication_doi", None)
    if not doi:
        pub = getattr(row, "publication", None)
        doi = getattr(pub, "doi", None) if pub is not None else None
        if doi is None and pub is not None:
            doi = getattr(pub, "id", None)
    return str(doi) if doi else None


def _sequence_of(row: Any) -> str | None:
    seq = getattr(row, "sequence", None)
    if not seq:
        protein = getattr(row, "protein", None)
        seq = getattr(protein, "sequence", None) if protein is not None else None
    return str(seq) if seq else None


def _props(row: Any) -> dict[str, Any]:
    props = getattr(row, "substrate_properties", None) or {}
    return props if isinstance(props, dict) else {}


def audit_by_target(rows: list[Any]) -> dict[str, Any]:
    """Per-target dataset-quality audit (Sprint 1, Task 3).

    For every registered target: raw/numeric/eligible-PET-polymer counts,
    distinct proteins/publications/sequence clusters, condition and
    material-metadata availability, missing-value percentages, unit
    compatibility, duplicates, conflicts and evidence completeness.
    PET polymer measurements are separated from oligomer/monomer/model
    substrates; no artificial negatives are ever created.
    """
    from enzyme_x.prediction.data.units import convert as unit_convert

    fields = (
        "value",
        "unit",
        "temperature_c",
        "ph",
        "duration_value",
        "enzyme_concentration_value",
    )
    material_fields = ("crystallinity_percent", "mw_value", "morphology", "form", "pretreatment")
    per_target: dict[str, Any] = {}
    for target in TARGET_REGISTRY.values():
        raw_rows: list[Any] = []
        eligible_rows: list[Any] = []
        for row in rows:
            endpoint = str(getattr(row, "endpoint", "") or "")
            mapped, _ = map_endpoint(endpoint)
            if mapped is None or mapped.id != target.id:
                continue
            raw_rows.append(row)
            eligible, _reason = map_endpoint(
                endpoint,
                substrate_abbreviation=_substrate_abbreviation(row),
                material_category=_category_value(row),
            )
            if eligible is not None and eligible.id == target.id:
                eligible_rows.append(row)

        def _fraction(subset: list[Any], present) -> float | None:  # type: ignore[no-untyped-def]
            if not subset:
                return None
            return sum(1 for r in subset if present(r)) / len(subset)

        # Unit compatibility + incompatibility reasons (eligible numeric).
        unit_ok = 0
        unit_reasons: Counter[str] = Counter()
        for row in eligible_rows:
            if getattr(row, "value", None) is None:
                continue
            conv = unit_convert(
                float(row.value),
                getattr(row, "unit", None),
                expected_dimension=target.dimension,
                expected_canonical_unit=target.canonical_unit,
            )
            if conv.ok:
                unit_ok += 1
            else:
                unit_reasons[str(conv.reason)] += 1

        # Sequence clusters among eligible proteins (needs sequences).
        seq_by_protein: dict[str, str] = {}
        for row in eligible_rows:
            key, seq = _protein_key(row), _sequence_of(row)
            if key and seq:
                seq_by_protein[key] = seq
        cluster_count: int | None = None
        if seq_by_protein:
            from enzyme_x.prediction.splits.clustering import cluster_sequences

            cluster_count = int(cluster_sequences(seq_by_protein)["cluster_count"])

        # Duplicates (identical protein/endpoint/value/unit/category/doi)
        # and conflicts (same protein/endpoint/publication, >1 values).
        dup_keys: Counter[tuple] = Counter()
        conflict_values: dict[tuple, set[float]] = {}
        for row in raw_rows:
            dup_keys[
                (
                    _protein_key(row),
                    str(getattr(row, "endpoint", "") or ""),
                    getattr(row, "value", None),
                    getattr(row, "unit", None),
                    _category_value(row),
                    _publication_key(row),
                )
            ] += 1
            if getattr(row, "value", None) is not None:
                ckey = (
                    _protein_key(row),
                    str(getattr(row, "endpoint", "") or ""),
                    _publication_key(row),
                )
                conflict_values.setdefault(ckey, set()).add(float(row.value))
        duplicates = sum(c - 1 for c in dup_keys.values() if c > 1)
        conflicts = [
            {"protein": k[0], "endpoint": k[1], "publication": k[2], "values": sorted(v)}
            for k, v in sorted(conflict_values.items(), key=lambda kv: str(kv[0]))
            if len(v) > 1
        ][:10]

        def _missing_pct(subset: list[Any], getter) -> float | None:  # type: ignore[no-untyped-def]
            if not subset:
                return None
            return 100.0 * sum(1 for r in subset if getter(r) is None) / len(subset)

        per_target[target.id] = {
            "target": target.id,
            "raw_measurement_count": len(raw_rows),
            "numeric_measurement_count": sum(
                1 for r in raw_rows if getattr(r, "value", None) is not None
            ),
            "eligible_pet_polymer_count": len(eligible_rows),
            "eligible_numeric_count": sum(
                1 for r in eligible_rows if getattr(r, "value", None) is not None
            ),
            "distinct_proteins": len({k for r in eligible_rows if (k := _protein_key(r))}),
            "distinct_publications": len({k for r in eligible_rows if (k := _publication_key(r))}),
            "distinct_sequence_clusters": cluster_count,
            "sequence_cluster_note": (
                "computed from available sequences (threshold 0.9)"
                if cluster_count is not None
                else "unavailable: no eligible protein sequences in audited records"
            ),
            "by_material_category_raw": dict(Counter(_category_value(r) for r in raw_rows)),
            "non_polymer_categories_separated": {
                cat: n
                for cat, n in Counter(_category_value(r) for r in raw_rows).items()
                if cat != "polymer"
            },
            "conditions_available_eligible": {
                f: sum(1 for r in eligible_rows if getattr(r, f, None) is not None)
                for f in fields[2:]
            },
            "material_metadata_available_eligible": {
                f: sum(1 for r in eligible_rows if _props(r).get(f) is not None)
                for f in material_fields
            },
            "missing_percentages_raw": {
                **{f: _missing_pct(raw_rows, lambda r, f=f: getattr(r, f, None)) for f in fields},
                **{
                    f"material.{f}": _missing_pct(raw_rows, lambda r, f=f: _props(r).get(f))
                    for f in material_fields
                },
            },
            "unit_compatibility_eligible_numeric": {
                "compatible": unit_ok,
                "incompatible": sum(unit_reasons.values()),
                "reasons": dict(unit_reasons),
            },
            "duplicate_observations": duplicates,
            "conflicting_observations": {"groups": len(conflicts), "examples": conflicts},
            "evidence_completeness_eligible": {
                "with_uncertainty": _fraction(
                    eligible_rows, lambda r: getattr(r, "uncertainty_value", None) is not None
                ),
                "with_replicates": _fraction(
                    eligible_rows, lambda r: getattr(r, "replicate_n", None) is not None
                ),
                "with_reported_or_categorical_result": _fraction(
                    eligible_rows,
                    lambda r: bool(
                        getattr(r, "reported_result", None)
                        or getattr(r, "categorical_result", None)
                    ),
                ),
                "digitisation_known": _fraction(
                    eligible_rows, lambda r: getattr(r, "value_is_digitized", None) is not None
                ),
                "digitized_fraction": _fraction(
                    eligible_rows, lambda r: bool(getattr(r, "value_is_digitized", None))
                ),
                "with_source_location": _fraction(
                    eligible_rows,
                    lambda r: bool(
                        getattr(r, "source_location", None)
                        and (
                            getattr(r.source_location, "locator", None)
                            if not isinstance(r.source_location, dict)
                            else r.source_location.get("locator")
                        )
                    ),
                ),
                "complete_core_conditions": _fraction(
                    eligible_rows,
                    lambda r: all(
                        getattr(r, f, None) is not None
                        for f in (
                            "temperature_c",
                            "ph",
                            "duration_value",
                            "enzyme_concentration_value",
                        )
                    ),
                ),
            },
            "note": (
                "Eligible = endpoint maps to this target AND polymer material "
                "(target registry). Oligomer/other-material measurements are "
                "counted separately above and never treated as polymer labels "
                "or as negatives."
            ),
        }
    return per_target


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
        "by_target": audit_by_target(rows),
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
