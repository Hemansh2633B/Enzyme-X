"""Experimental-condition extraction with dimension-safe canonical fields.

Structured condition features are derived from the Phase 1 ``Experiment``
record (typed columns + ``conditions``/``substrate_properties`` JSON). Raw
text/values and raw units remain available alongside every normalized value;
missing conditions stay missing (``None``) — never filled with assumed standard
values or zero-filled.

``exp-conditions-v3`` replaces mixed-dimension loading columns with separate
mass and molar fields.  The old normalized keys are retained only as deprecated
compatibility aliases and are not model-matrix features.  A protein molecular
weight is required before molar enzyme loading can be converted to mass loading;
no accession-based or standard-MW guess is made.
"""

from __future__ import annotations

import math
from typing import Any

from enzyme_x.prediction.data.units import convert

# exp-conditions-v3 changelog:
# - enzyme loading and substrate concentration have separate mass/molar/percent
#   canonical fields and dimension/method provenance; legacy mixed columns are
#   deprecated and excluded from the numeric matrix.
# - particle size, thickness, Mw/Mn and specific surface area are normalized to
#   µm, Da and m²/g only when their reported units are recognized.
# - crystallinity has an explicit percent field; generic unitless values are not
#   interpreted as fractions or percentages.
# - degree of polymerization is numeric; replicate grouping uses the new fields.
CONDITION_FEATURE_SCHEMA_VERSION = "exp-conditions-v3"

MATERIAL_NUMERIC_FEATURES = [
    "crystallinity_percent",
    "particle_size_um",
    "dispersity_mw_mn",
    "mw_da",
    "mn_da",
    "thickness_um",
    "surface_area_m2_g",
    "degree_of_polymerization",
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


def _pick_with_key(mapping: dict[str, Any], *keys: str) -> tuple[str | None, Any]:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return key, mapping[key]
    return None, None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _positive_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0.0


def _source_conversion(value: float | None, unit: Any):
    if value is None or unit is None or str(unit).strip() == "":
        return None
    return convert(value, str(unit))


def _mw_label(mw: float) -> str:
    return str(float(mw))


def extract_conditions(
    experiment: Any, *, protein_molecular_weight_da: float | None = None
) -> dict[str, Any]:
    """Return v3 structured conditions for one Experiment record.

    ``protein_molecular_weight_da`` is supplied by the builder from its cached
    descriptor computation.  It is used only for the explicit molar→mass enzyme
    loading derivation; it is never inferred from an accession or sequence name.
    """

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

    temp_value = _as_float(getattr(experiment, "temperature_c", None))
    if temp_value is None:
        temp_value = _as_float(_pick(conditions, "temperature_c", "temperature", "temp_c"))
    ph_value = _as_float(getattr(experiment, "ph", None))
    if ph_value is None:
        ph_value = _as_float(_pick(conditions, "ph", "pH"))

    # Enzyme loading: retain the reported dimension and derive only the two
    # canonical fields licensed by that dimension.  The legacy alias follows
    # mass when available, otherwise molar (and percent for old percent rows).
    enz_value = _as_float(getattr(experiment, "enzyme_concentration_value", None))
    enz_unit = getattr(experiment, "enzyme_concentration_unit", None)
    enz_conv = _source_conversion(enz_value, enz_unit)
    enz_mass = None
    enz_molar = None
    enz_percent = None
    enz_mass_method = None
    enz_molar_method = None
    enz_percent_method = None
    if enz_conv is not None and enz_conv.ok:
        if enz_conv.dimension == "mass_concentration":
            mass_conv = convert(enz_value, enz_unit, expected_dimension="mass_concentration")
            if mass_conv.ok:
                enz_mass = mass_conv.normalized_value
                enz_mass_method = mass_conv.method
        elif enz_conv.dimension == "molar_concentration":
            molar_conv = convert(enz_value, enz_unit, expected_dimension="molar_concentration")
            if molar_conv.ok:
                enz_molar = molar_conv.normalized_value
                enz_molar_method = molar_conv.method
                if (
                    enz_molar is not None
                    and protein_molecular_weight_da is not None
                    and _positive_finite(protein_molecular_weight_da)
                ):
                    mw = float(protein_molecular_weight_da)
                    enz_mass = enz_molar * mw / 1000.0
                    enz_mass_method = (
                        f"{molar_conv.method}+molar_to_mass_via_protein_molecular_weight_"
                        f"{_mw_label(mw)}"
                    )
        elif enz_conv.dimension == "percent":
            percent_conv = convert(enz_value, enz_unit, expected_dimension="percent")
            if percent_conv.ok:
                enz_percent = percent_conv.normalized_value
                enz_percent_method = percent_conv.method

    # The primary legacy value and its dimension describe the value in that
    # alias, not necessarily the original reported unit.  Separate source and
    # per-field methods below preserve both sides of a molar→mass derivation.
    enz_legacy_value: float | None
    enz_legacy_dimension: str | None
    enz_legacy_canonical: str | None
    enz_legacy_method: str | None
    if enz_mass is not None:
        enz_legacy_value = enz_mass
        enz_legacy_dimension = "mass_concentration"
        enz_legacy_canonical = "mg/mL"
        enz_legacy_method = enz_mass_method
    elif enz_molar is not None:
        enz_legacy_value = enz_molar
        enz_legacy_dimension = "molar_concentration"
        enz_legacy_canonical = "mM"
        enz_legacy_method = enz_molar_method
    elif enz_percent is not None:
        enz_legacy_value = enz_percent
        enz_legacy_dimension = "percent"
        enz_legacy_canonical = "percent"
        enz_legacy_method = enz_percent_method
    else:
        enz_legacy_value = None
        enz_legacy_dimension = enz_conv.dimension if enz_conv else None
        enz_legacy_canonical = enz_conv.canonical_unit if enz_conv else None
        enz_legacy_method = enz_conv.method if enz_conv else None

    # Substrate loading: no analyte/protein MW is inferred for substrate mass;
    # molar and mass fields therefore remain separate and percent is explicit.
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
    substrate_conv = _source_conversion(substrate_conc_value, substrate_conc_unit)
    sub_mass = None
    sub_molar = None
    sub_percent = None
    sub_mass_method = None
    sub_molar_method = None
    sub_percent_method = None
    if substrate_conv is not None and substrate_conv.ok:
        if substrate_conv.dimension == "mass_concentration":
            mass_conv = convert(
                substrate_conc_value,
                substrate_conc_unit,
                expected_dimension="mass_concentration",
            )
            if mass_conv.ok:
                sub_mass = mass_conv.normalized_value
                sub_mass_method = mass_conv.method
        elif substrate_conv.dimension == "molar_concentration":
            molar_conv = convert(
                substrate_conc_value,
                substrate_conc_unit,
                expected_dimension="molar_concentration",
            )
            if molar_conv.ok:
                sub_molar = molar_conv.normalized_value
                sub_molar_method = molar_conv.method
        elif substrate_conv.dimension == "percent":
            # Do not interpret strings such as '% w/v' as a percent unit.
            percent_conv = convert(
                substrate_conc_value,
                substrate_conc_unit,
                expected_dimension="percent",
            )
            if percent_conv.ok:
                sub_percent = percent_conv.normalized_value
                sub_percent_method = percent_conv.method
    sub_legacy_value: float | None
    sub_legacy_dimension: str | None
    sub_legacy_canonical: str | None
    sub_legacy_method: str | None
    if sub_mass is not None:
        sub_legacy_value = sub_mass
        sub_legacy_dimension = "mass_concentration"
        sub_legacy_canonical = "mg/mL"
        sub_legacy_method = sub_mass_method
    elif sub_molar is not None:
        sub_legacy_value = sub_molar
        sub_legacy_dimension = "molar_concentration"
        sub_legacy_canonical = "mM"
        sub_legacy_method = sub_molar_method
    elif sub_percent is not None:
        sub_legacy_value = sub_percent
        sub_legacy_dimension = "percent"
        sub_legacy_canonical = "percent"
        sub_legacy_method = sub_percent_method
    else:
        sub_legacy_value = None
        sub_legacy_dimension = substrate_conv.dimension if substrate_conv else None
        sub_legacy_canonical = substrate_conv.canonical_unit if substrate_conv else None
        sub_legacy_method = substrate_conv.method if substrate_conv else None

    # Crystallinity source-key semantics are used only when no unit is present.
    crys_key, crys_value = _pick_with_key(
        substrate_props, "crystallinity_percent", "crystallinity_fraction", "crystallinity"
    )
    if crys_key is None:
        crys_key, crys_value = _pick_with_key(
            conditions, "crystallinity_percent", "crystallinity_fraction", "crystallinity"
        )
    crystallinity = _as_float(crys_value)
    crys_unit = (
        _pick(substrate_props, "crystallinity_unit")
        or _pick(substrate_props, f"{crys_key}_unit" if crys_key else "crystallinity_unit")
        or _pick(conditions, "crystallinity_unit")
    )
    crys_percent = None
    crys_method = None
    crys_dimension = None
    crys_canonical = None
    crys_reason = ""
    if crystallinity is not None:
        if crys_unit is not None and str(crys_unit).strip():
            crys_conv = convert(crystallinity, str(crys_unit), expected_dimension="percent")
            if crys_conv.ok:
                crys_percent = crys_conv.normalized_value
                crys_method = crys_conv.method
                crys_dimension = crys_conv.dimension
                crys_canonical = crys_conv.canonical_unit
            else:
                crys_reason = crys_conv.reason
        elif crys_key == "crystallinity_fraction":
            crys_conv = convert(crystallinity, "fraction", expected_dimension="percent")
            if crys_conv.ok:
                crys_percent = crys_conv.normalized_value
                crys_method = "fraction_to_percent"
                crys_dimension = "percent"
                crys_canonical = "percent"
            else:
                crys_reason = crys_conv.reason
        elif crys_key == "crystallinity_percent":
            crys_percent = crystallinity
            crys_method = "identity"
            crys_dimension = "percent"
            crys_canonical = "percent"
        else:
            # Generic unitless crystallinity is ambiguous: never guess % vs fraction.
            crys_reason = "missing_unit"

    particle_size_raw = _pick(
        substrate_props, "particle_size_value", "particle_size", "particle_size_um"
    )
    if particle_size_raw is None:
        particle_size_raw = _pick(
            conditions, "particle_size_value", "particle_size", "particle_size_um"
        )
    particle_size = _as_float(particle_size_raw)
    particle_size_unit = _pick(substrate_props, "particle_size_unit") or _pick(
        conditions, "particle_size_unit"
    )
    particle_conv = None
    if particle_size is not None and particle_size_unit is not None:
        particle_conv = convert(particle_size, str(particle_size_unit), expected_dimension="length")
    particle_size_um = (
        particle_conv.normalized_value if particle_conv and particle_conv.ok else None
    )

    # Material numerics are converted only with an explicit reported unit.
    mw_value = _as_float(_pick(substrate_props, "mw_value", "molecular_weight_value"))
    mw_unit = _pick(substrate_props, "mw_unit", "molecular_weight_unit")
    mn_value = _as_float(_pick(substrate_props, "mn_value"))
    mn_unit = _pick(substrate_props, "mn_unit")
    dispersity = _as_float(_pick(substrate_props, "dispersity_mw_mn", "dispersity"))
    thickness_value = _as_float(_pick(substrate_props, "thickness_value", "thickness"))
    thickness_unit = _pick(substrate_props, "thickness_unit")
    surface_area_value = _as_float(_pick(substrate_props, "surface_area_value", "surface_area"))
    surface_area_unit = _pick(substrate_props, "surface_area_unit")

    def material_conversion(value: float | None, unit: Any, dimension: str):
        if value is None or unit is None or str(unit).strip() == "":
            return None, None, None, None
        result = convert(value, str(unit), expected_dimension=dimension)
        return (
            result.normalized_value if result.ok else None,
            result.dimension if result.ok else None,
            result.canonical_unit if result.ok else None,
            result.method if result.ok else None,
        )

    mw_da, mw_dimension, mw_canonical, mw_method = material_conversion(
        mw_value, mw_unit, "molar_mass"
    )
    mn_da, mn_dimension, mn_canonical, mn_method = material_conversion(
        mn_value, mn_unit, "molar_mass"
    )
    thickness_um, thickness_dimension, thickness_canonical, thickness_method = material_conversion(
        thickness_value, thickness_unit, "length"
    )
    surface_area_m2_g, surface_dimension, surface_canonical, surface_method = material_conversion(
        surface_area_value, surface_area_unit, "specific_surface_area"
    )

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

    result: dict[str, Any] = {
        "temperature_c": temp_value,
        "ph": ph_value,
        "duration_hours": duration_hours,
        "duration_value_raw": duration_value,
        "duration_unit_raw": duration_unit,
        # Deprecated v2 aliases; intentionally absent from CONDITION_NUMERIC_FEATURES.
        "enzyme_loading_normalized": enz_legacy_value,
        "enzyme_loading_unit": enz_legacy_canonical,
        "enzyme_loading_dimension": enz_legacy_dimension,
        "enzyme_loading_canonical_unit": enz_legacy_canonical,
        "enzyme_loading_conversion_method": enz_legacy_method,
        "enzyme_loading_method": enz_legacy_method,
        "enzyme_loading_value_raw": enz_value,
        "enzyme_loading_unit_raw": enz_unit,
        "enzyme_loading_mg_ml": enz_mass,
        "enzyme_loading_molar_mm": enz_molar,
        "enzyme_loading_percent": enz_percent,
        "enzyme_loading_mass_conversion_method": enz_mass_method,
        "enzyme_loading_molar_conversion_method": enz_molar_method,
        "enzyme_loading_source_dimension": (enz_conv.dimension if enz_conv else None),
        "enzyme_loading_source_canonical_unit": (enz_conv.canonical_unit if enz_conv else None),
        "enzyme_loading_source_conversion_method": (enz_conv.method if enz_conv else None),
        "enzyme_loading_conversion_reason": (enz_conv.reason if enz_conv else None),
        "substrate_concentration_normalized": sub_legacy_value,
        "substrate_concentration_unit": sub_legacy_canonical,
        "substrate_concentration_dimension": sub_legacy_dimension,
        "substrate_concentration_conversion_method": sub_legacy_method,
        "substrate_concentration_value_raw": substrate_conc_value,
        "substrate_concentration_unit_raw": substrate_conc_unit,
        "substrate_loading_mass_mg_ml": sub_mass,
        "substrate_loading_molar_mm": sub_molar,
        "substrate_loading_percent": sub_percent,
        "substrate_loading_dimension": sub_legacy_dimension,
        "substrate_loading_unit": sub_legacy_canonical,
        "substrate_loading_canonical_unit": sub_legacy_canonical,
        "substrate_loading_conversion_method": sub_legacy_method,
        "substrate_loading_method": sub_legacy_method,
        "substrate_loading_value_raw": substrate_conc_value,
        "substrate_loading_unit_raw": substrate_conc_unit,
        "substrate_loading_mass_conversion_method": sub_mass_method,
        "substrate_loading_molar_conversion_method": sub_molar_method,
        "substrate_loading_percent_conversion_method": sub_percent_method,
        "substrate_loading_source_dimension": (
            substrate_conv.dimension if substrate_conv else None
        ),
        "substrate_loading_source_canonical_unit": (
            substrate_conv.canonical_unit if substrate_conv else None
        ),
        "substrate_loading_source_conversion_method": (
            substrate_conv.method if substrate_conv else None
        ),
        "substrate_loading_conversion_reason": (substrate_conv.reason if substrate_conv else None),
        # Legacy raw material fields remain for provenance and v2 readers.
        "crystallinity": crystallinity,
        "crystallinity_raw": crystallinity,
        "crystallinity_value_raw": crystallinity,
        "crystallinity_unit_raw": str(crys_unit) if crys_unit is not None else None,
        "crystallinity_percent": crys_percent,
        "crystallinity_dimension": crys_dimension,
        "crystallinity_canonical_unit": crys_canonical,
        "crystallinity_conversion_method": crys_method,
        "crystallinity_conversion_reason": crys_reason or None,
        "particle_size": particle_size,
        "particle_size_value_raw": particle_size,
        "particle_size_unit": str(particle_size_unit) if particle_size_unit else None,
        "particle_size_um": particle_size_um,
        "particle_size_dimension": (
            particle_conv.dimension if particle_conv and particle_conv.ok else None
        ),
        "particle_size_canonical_unit": (
            particle_conv.canonical_unit if particle_conv and particle_conv.ok else None
        ),
        "particle_size_conversion_method": (
            particle_conv.method if particle_conv and particle_conv.ok else None
        ),
        "particle_size_conversion_reason": (
            particle_conv.reason if particle_conv and not particle_conv.ok else None
        ),
        "molecular_weight_value": mw_value,
        "molecular_weight_unit": str(mw_unit) if mw_unit else None,
        "mw_value_raw": mw_value,
        "mw_unit_raw": str(mw_unit) if mw_unit else None,
        "mw_da": mw_da,
        "mw_dimension": mw_dimension,
        "mw_canonical_unit": mw_canonical,
        "mw_conversion_method": mw_method,
        "mn_value": mn_value,
        "mn_unit": str(mn_unit) if mn_unit else None,
        "mn_value_raw": mn_value,
        "mn_unit_raw": str(mn_unit) if mn_unit else None,
        "mn_da": mn_da,
        "mn_dimension": mn_dimension,
        "mn_canonical_unit": mn_canonical,
        "mn_conversion_method": mn_method,
        "dispersity_mw_mn": dispersity,
        "thickness_value": thickness_value,
        "thickness_unit": str(thickness_unit) if thickness_unit else None,
        "thickness_value_raw": thickness_value,
        "thickness_unit_raw": str(thickness_unit) if thickness_unit else None,
        "thickness_um": thickness_um,
        "thickness_dimension": thickness_dimension,
        "thickness_canonical_unit": thickness_canonical,
        "thickness_conversion_method": thickness_method,
        "surface_area_value": surface_area_value,
        "surface_area_unit": str(surface_area_unit) if surface_area_unit else None,
        "surface_area_value_raw": surface_area_value,
        "surface_area_unit_raw": str(surface_area_unit) if surface_area_unit else None,
        "surface_area_m2_g": surface_area_m2_g,
        "surface_area_dimension": surface_dimension,
        "surface_area_canonical_unit": surface_canonical,
        "surface_area_conversion_method": surface_method,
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
    return result


def _legacy_dimension(
    conditions: dict[str, Any],
    dimension_key: str,
    unit_keys: tuple[str, ...],
    *,
    legacy_key: str,
) -> tuple[str | None, str | None]:
    dimension = conditions.get(dimension_key)
    if dimension is None and legacy_key.endswith("_normalized"):
        # v2 substrate rows used substrate_concentration_* while v3 uses
        # substrate_loading_*.  Prefer the explicit stored dimension over any
        # unit-based inference.
        legacy_stem = legacy_key[: -len("_normalized")]
        dimension = conditions.get(f"{legacy_stem}_dimension")
    unit = next((conditions.get(key) for key in unit_keys if conditions.get(key)), None)
    if dimension in {"mass_concentration", "molar_concentration", "percent"}:
        return str(dimension), str(unit) if unit is not None else None
    if unit is not None:
        # v2 stored the canonical unit alongside the normalized value.  Use that
        # explicit metadata; never substitute the raw unit or infer a dimension.
        probe = convert(1.0, str(unit))
        if probe.ok:
            return str(probe.dimension), str(unit)
    return None, str(unit) if unit is not None else None


def _legacy_loading_value(value: Any, dimension: str | None, unit: str | None) -> float | None:
    if value is None or dimension not in {
        "mass_concentration",
        "molar_concentration",
        "percent",
    }:
        return None
    if unit is None:
        # v2's normalized alias was already in the dimension's canonical unit.
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    try:
        result = convert(float(value), unit, expected_dimension=dimension)
    except (TypeError, ValueError):
        return None
    return result.normalized_value if result.ok else None


def _canonicalize_legacy_loading(
    conditions: dict[str, Any],
    *,
    prefix: str,
    legacy_key: str,
    mass_key: str,
    molar_key: str,
    percent_key: str,
    unit_keys: tuple[str, ...],
) -> None:
    # Presence of a v3 key, even with a None value, means this is already a v3
    # row.  Do not let a deprecated alias overwrite an explicit missing value.
    if any(key in conditions for key in (mass_key, molar_key, percent_key)):
        return
    if legacy_key not in conditions or conditions.get(legacy_key) is None:
        return
    dimension, unit = _legacy_dimension(
        conditions, f"{prefix}_dimension", unit_keys, legacy_key=legacy_key
    )
    value = _legacy_loading_value(conditions.get(legacy_key), dimension, unit)
    if value is None:
        return
    if dimension == "mass_concentration":
        conditions[mass_key] = value
        canonical = "mg/mL"
    elif dimension == "molar_concentration":
        conditions[molar_key] = value
        canonical = "mM"
    else:
        conditions[percent_key] = value
        canonical = "percent"
    conditions.setdefault(f"{prefix}_dimension", dimension)
    conditions.setdefault(f"{prefix}_canonical_unit", unit or canonical)


def _canonicalize_material_field(
    conditions: dict[str, Any],
    *,
    output_key: str,
    raw_keys: tuple[str, ...],
    unit_keys: tuple[str, ...],
    dimension: str,
) -> None:
    if output_key in conditions:
        return
    raw = next((conditions.get(key) for key in raw_keys if conditions.get(key) is not None), None)
    unit = next((conditions.get(key) for key in unit_keys if conditions.get(key)), None)
    if raw is None or unit is None:
        conditions[output_key] = None
        return
    result = convert(raw, str(unit), expected_dimension=dimension)
    conditions[output_key] = result.normalized_value if result.ok else None
    if result.ok:
        conditions.setdefault(f"{output_key}_dimension", result.dimension)
        conditions.setdefault(f"{output_key}_canonical_unit", result.canonical_unit)
        conditions.setdefault(f"{output_key}_conversion_method", result.method)


def canonicalize_conditions(conditions: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with safe v2 artifact fields mapped to the v3 schema.

    This is a read-time compatibility path only.  It never edits stored rows or
    datasets.  Unknown units and ambiguous unitless values remain ``None``.
    """

    out = dict(conditions)
    _canonicalize_legacy_loading(
        out,
        prefix="enzyme_loading",
        legacy_key="enzyme_loading_normalized",
        mass_key="enzyme_loading_mg_ml",
        molar_key="enzyme_loading_molar_mm",
        percent_key="enzyme_loading_percent",
        unit_keys=("enzyme_loading_canonical_unit", "enzyme_loading_unit"),
    )
    _canonicalize_legacy_loading(
        out,
        prefix="substrate_loading",
        legacy_key="substrate_concentration_normalized",
        mass_key="substrate_loading_mass_mg_ml",
        molar_key="substrate_loading_molar_mm",
        percent_key="substrate_loading_percent",
        unit_keys=(
            "substrate_loading_canonical_unit",
            "substrate_concentration_unit",
            "substrate_loading_unit",
        ),
    )
    _canonicalize_material_field(
        out,
        output_key="particle_size_um",
        raw_keys=("particle_size", "particle_size_value_raw", "particle_size_value"),
        unit_keys=("particle_size_unit", "particle_size_unit_raw"),
        dimension="length",
    )
    _canonicalize_material_field(
        out,
        output_key="mw_da",
        raw_keys=("molecular_weight_value", "mw_value_raw", "mw_value"),
        unit_keys=("molecular_weight_unit", "mw_unit_raw", "mw_unit"),
        dimension="molar_mass",
    )
    _canonicalize_material_field(
        out,
        output_key="mn_da",
        raw_keys=("mn_value", "mn_value_raw"),
        unit_keys=("mn_unit", "mn_unit_raw"),
        dimension="molar_mass",
    )
    _canonicalize_material_field(
        out,
        output_key="thickness_um",
        raw_keys=("thickness_value", "thickness_value_raw"),
        unit_keys=("thickness_unit", "thickness_unit_raw"),
        dimension="length",
    )
    _canonicalize_material_field(
        out,
        output_key="surface_area_m2_g",
        raw_keys=("surface_area_value", "surface_area_value_raw"),
        unit_keys=("surface_area_unit", "surface_area_unit_raw"),
        dimension="specific_surface_area",
    )
    if "crystallinity_percent" not in out:
        raw = out.get("crystallinity", out.get("crystallinity_raw"))
        unit = out.get("crystallinity_unit_raw", out.get("crystallinity_unit"))
        if raw is not None and unit is not None:
            result = convert(raw, str(unit), expected_dimension="percent")
            out["crystallinity_percent"] = result.normalized_value if result.ok else None
        elif out.get("crystallinity_fraction") is not None:
            result = convert(
                out["crystallinity_fraction"], "fraction", expected_dimension="percent"
            )
            out["crystallinity_percent"] = result.normalized_value if result.ok else None
        else:
            # Generic unitless v2 crystallinity is not safe to reinterpret.
            out["crystallinity_percent"] = None
    return out


# Mass and molar columns coexist deliberately; per row at most one loading
# dimension is populated unless a governed molar→mass derivation supplies both.
# The pipeline imputes each column within training folds; no mixed-dimension
# legacy normalized column is exposed to the matrix.
CONDITION_NUMERIC_FEATURES = [
    "temperature_c",
    "ph",
    "duration_hours",
    "enzyme_loading_mg_ml",
    "enzyme_loading_molar_mm",
    "substrate_loading_mass_mg_ml",
    "substrate_loading_molar_mm",
    "substrate_loading_percent",
    "crystallinity_percent",
    "particle_size_um",
    "dispersity_mw_mn",
    "mw_da",
    "mn_da",
    "thickness_um",
    "surface_area_m2_g",
    "degree_of_polymerization",
]

CONDITION_CATEGORICAL_FEATURES = [
    "assay_method",
    "material_category",
    "pretreatment",
    "buffer",
    "morphology",
    "material_form",
    "polymer_architecture",
    "enzyme_loading_dimension",
    "substrate_loading_dimension",
]
