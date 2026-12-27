"""Experimental-condition extraction (Phase 3 §4.3).

Structured condition features are derived from the Phase 1 `Experiment`
record (typed columns + `conditions`/`substrate_properties` JSON). Raw
text/values are always available alongside; missing conditions stay
missing (``None``) — never filled with assumed standard values.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.prediction.data.units import convert

# Versioned feature schema (Sprint 1, Task 4). v2 adds PAZy v4.2 material
# fields. Raw value+unit pairs are preserved — fields without a safe unit
# conversion (molecular weight, thickness, surface area) are extracted for
# audit/provenance but are NOT model-matrix numeric features until a
# documented normalization exists. Missing stays None, never imputed.
CONDITION_FEATURE_SCHEMA_VERSION = "exp-conditions-v2"

MATERIAL_NUMERIC_FEATURES = [
    "crystallinity",
    "particle_size",
    "dispersity_mw_mn",
]

MATERIAL_CATEGORICAL_FEATURES = [
    "material_form",
    "morphology",
    "polymer_architecture",
    "pretreatment",
]


def _pick(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def extract_conditions(experiment: Any) -> dict[str, Any]:
    """Return structured condition features for one Experiment record."""
    conditions: dict[str, Any] = experiment.conditions or {}
    substrate_props: dict[str, Any] = experiment.substrate_properties or {}

    duration_value = _as_float(getattr(experiment, "duration_value", None))
    duration_unit = getattr(experiment, "duration_unit", None)
    duration_conv = None
    duration_hours = None
    if duration_value is not None and duration_unit:
        duration_conv = convert(duration_value, duration_unit, expected_dimension="time")
        if duration_conv.ok:
            duration_hours = duration_conv.normalized_value

    enz_value = _as_float(getattr(experiment, "enzyme_concentration_value", None))
    enz_unit = getattr(experiment, "enzyme_concentration_unit", None)
    enz_conv = convert(enz_value, enz_unit) if enz_value is not None and enz_unit else None

    temp_value = _as_float(getattr(experiment, "temperature_c", None))
    if temp_value is None:
        temp_value = _as_float(_pick(conditions, "temperature_c", "temperature", "temp_c"))
    ph_value = _as_float(getattr(experiment, "ph", None))
    if ph_value is None:
        ph_value = _as_float(_pick(conditions, "ph", "pH"))

    substrate_conc_value = _as_float(
        _pick(
            conditions,
            "substrate_concentration_value",
            "substrate_concentration",
            "substrate_loading_value",
            "substrate_loading",
        )
    )
    substrate_conc_unit = _pick(
        conditions, "substrate_concentration_unit", "substrate_loading_unit"
    )
    substrate_conv = (
        convert(substrate_conc_value, substrate_conc_unit)
        if substrate_conc_value is not None and substrate_conc_unit
        else None
    )

    crystallinity = _as_float(
        _pick(
            substrate_props,
            "crystallinity",
            "crystallinity_percent",
            "crystallinity_fraction",
        )
        or _pick(conditions, "crystallinity", "crystallinity_percent")
    )
    particle_size = _as_float(
        _pick(substrate_props, "particle_size_value", "particle_size", "particle_size_um")
        or _pick(conditions, "particle_size_value", "particle_size", "particle_size_um")
    )
    particle_size_unit = _pick(substrate_props, "particle_size_unit") or _pick(
        conditions, "particle_size_unit"
    )
    # PAZy v4.2 material fields (raw, with original units where reported).
    mw_value = _as_float(_pick(substrate_props, "mw_value", "molecular_weight_value"))
    mw_unit = _pick(substrate_props, "mw_unit", "molecular_weight_unit")
    mn_value = _as_float(_pick(substrate_props, "mn_value"))
    mn_unit = _pick(substrate_props, "mn_unit")
    dispersity = _as_float(_pick(substrate_props, "dispersity_mw_mn", "dispersity"))
    thickness_value = _as_float(_pick(substrate_props, "thickness_value", "thickness"))
    thickness_unit = _pick(substrate_props, "thickness_unit")
    surface_area_value = _as_float(_pick(substrate_props, "surface_area_value", "surface_area"))
    surface_area_unit = _pick(substrate_props, "surface_area_unit")
    morphology = _pick(substrate_props, "morphology") or _pick(conditions, "morphology")
    material_form = _pick(substrate_props, "form", "material_form") or _pick(
        conditions, "form", "material_form"
    )
    polymer_architecture = _pick(substrate_props, "polymer_architecture")
    degree_of_polymerization = _as_float(_pick(substrate_props, "degree_of_polymerization"))
    pretreatment_steps = substrate_props.get("pretreatment_steps") or conditions.get(
        "pretreatment_steps"
    )
    pretreatment_steps_count = (
        len(pretreatment_steps) if isinstance(pretreatment_steps, list) else None
    )
    pretreatment = _pick(conditions, "pretreatment", "pre_treatment", "treatment") or _pick(
        substrate_props, "pretreatment", "pre_treatment"
    )
    buffer_info = _pick(conditions, "buffer", "buffer_system")

    assay_method = getattr(experiment, "assay_method", None)
    if isinstance(assay_method, (list, tuple)):
        assay_method = ";".join(str(m) for m in assay_method)

    return {
        "temperature_c": temp_value,
        "ph": ph_value,
        "duration_hours": duration_hours,
        "duration_value_raw": duration_value,
        "duration_unit_raw": duration_unit,
        "enzyme_loading_normalized": enz_conv.normalized_value if enz_conv else None,
        "enzyme_loading_unit": enz_conv.canonical_unit if enz_conv else None,
        "enzyme_loading_dimension": enz_conv.dimension if enz_conv else None,
        "enzyme_loading_method": enz_conv.method if enz_conv else None,
        "enzyme_loading_value_raw": enz_value,
        "enzyme_loading_unit_raw": enz_unit,
        "substrate_concentration_normalized": (
            substrate_conv.normalized_value if substrate_conv else None
        ),
        "substrate_concentration_unit": (substrate_conv.canonical_unit if substrate_conv else None),
        "substrate_concentration_value_raw": substrate_conc_value,
        "substrate_concentration_unit_raw": substrate_conc_unit,
        "crystallinity": crystallinity,
        "particle_size": particle_size,
        "particle_size_unit": str(particle_size_unit) if particle_size_unit else None,
        "molecular_weight_value": mw_value,
        "molecular_weight_unit": str(mw_unit) if mw_unit else None,
        "mn_value": mn_value,
        "mn_unit": str(mn_unit) if mn_unit else None,
        "dispersity_mw_mn": dispersity,
        "thickness_value": thickness_value,
        "thickness_unit": str(thickness_unit) if thickness_unit else None,
        "surface_area_value": surface_area_value,
        "surface_area_unit": str(surface_area_unit) if surface_area_unit else None,
        "morphology": str(morphology) if morphology is not None else None,
        "material_form": str(material_form) if material_form is not None else None,
        "polymer_architecture": (
            str(polymer_architecture) if polymer_architecture is not None else None
        ),
        "degree_of_polymerization": degree_of_polymerization,
        "pretreatment_steps_count": pretreatment_steps_count,
        "pretreatment": str(pretreatment) if pretreatment is not None else None,
        "buffer": str(buffer_info) if buffer_info is not None else None,
        "assay_method": str(assay_method) if assay_method else None,
        "material_category": getattr(experiment, "material_category", None),
        "material_name": getattr(experiment, "material_name", None),
    }


CONDITION_NUMERIC_FEATURES = [
    "temperature_c",
    "ph",
    "duration_hours",
    "enzyme_loading_normalized",
    "substrate_concentration_normalized",
    "crystallinity",
    "particle_size",
    # Sprint 1 (Task 4): dimensionless dispersity is safely numeric;
    # morphology/form are categorical. Raw-unit fields (Mw, thickness,
    # surface area) stay out of the matrix until normalized (see above).
    "dispersity_mw_mn",
]

CONDITION_CATEGORICAL_FEATURES = [
    "assay_method",
    "material_category",
    "pretreatment",
    "buffer",
    "morphology",
    "material_form",
]
