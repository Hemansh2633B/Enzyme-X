"""Formal prediction-target registry (Phase 3 §4).

A *target* is one precisely-defined experimental property for one substrate
class — e.g. PET mass loss (%) and TPA release (mM) are different targets
with different eligibility rules, units, and limitations. Endpoints are
never merged across targets. The registry is code-defined (single source
of truth) and mirrored into the `prediction_targets` table by the service.

Endpoint mapping policy (auditable, in order):
1. Exact match against a target's normalized alias list.
2. Documented contains-rules (mass+loss → pet_mass_loss; tpa+conc/release
   → tpa_release; mhet+conc/release → mhet_release).
3. Otherwise unmapped → excluded with reason (never guessed).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TargetDefinition(BaseModel):
    id: str
    name: str
    description: str
    substrate_abbreviations: list[str] = Field(default_factory=list)
    measurement_type: str = "quantitative"
    # Physical dimension + canonical unit for normalization (see data.units).
    dimension: str
    canonical_unit: str
    supported_units: list[str] = Field(default_factory=list)
    permitted_transformations: list[str] = Field(default_factory=lambda: ["identity"])
    endpoint_aliases: list[str] = Field(default_factory=list)
    # Material categories eligible for this target. Oligomer assays are
    # never eligible for polymer-degradation targets (Phase 1 invariant).
    eligible_material_categories: list[str] = Field(default_factory=list)
    eligibility_notes: str = ""
    scientific_interpretation: str = ""
    limitations: str = ""
    enabled: bool = True


def _pet_target(**kw: object) -> TargetDefinition:
    base: dict[str, object] = {
        "substrate_abbreviations": ["PET"],
        "measurement_type": "quantitative",
        "eligible_material_categories": ["polymer"],
        "enabled": True,
    }
    base.update(kw)
    return TargetDefinition(**base)  # type: ignore[arg-type]


TARGET_REGISTRY: dict[str, TargetDefinition] = {
    "pet_mass_loss": _pet_target(
        id="pet_mass_loss",
        name="PET mass loss",
        description=(
            "Reported mass loss of PET polymer material during enzymatic "
            "treatment, expressed as percent of initial mass."
        ),
        dimension="percent",
        canonical_unit="percent",
        supported_units=["%", "percent", "pct", "fraction"],
        permitted_transformations=["identity"],
        endpoint_aliases=[
            "mass_loss_percent",
            "mass loss %",
            "mass_loss",
            "mass loss",
            "weight_loss_percent",
            "weight loss %",
            "pet_mass_loss",
        ],
        eligibility_notes=(
            "Requires polymer-category PET material and a convertible "
            "percent/fraction unit. Oligomer hydrolysis assays are ineligible."
        ),
        scientific_interpretation=(
            "Bulk polymer mass disappearance under the reported assay "
            "conditions; integrates surface erosion, solubilization, and "
            "sampling/mass-balance methodology of the original study."
        ),
        limitations=(
            "Strongly protocol-dependent (film vs powder, crystallinity, "
            "surface area, duration). Cross-study comparability is limited; "
            "conditions are modelled as features, not assumed standard."
        ),
    ),
    "tpa_release": _pet_target(
        id="tpa_release",
        name="TPA release",
        description=(
            "Reported concentration of terephthalic acid (TPA) released "
            "from PET polymer during enzymatic treatment."
        ),
        dimension="molar_concentration",
        canonical_unit="mM",
        supported_units=["M", "mM", "uM", "µM", "nM", "mmol/L", "umol/L", "nmol/L"],
        permitted_transformations=["identity", "log1p"],
        endpoint_aliases=[
            "tpa_concentration",
            "tpa concentration",
            "tpa_release",
            "tpa release",
            "terephthalic_acid_concentration",
            "terephthalic acid concentration",
            "tpa",
        ],
        eligibility_notes=(
            "Requires polymer-category PET and a molar concentration unit "
            "convertible to mM. Mass-concentration units (mg/L, ug/mL) are "
            "rejected: conversion needs the product molar mass convention."
        ),
        scientific_interpretation=(
            "Soluble monomer release measured at assay endpoint; depends on "
            "enzyme loading, duration, and analytical quantification method."
        ),
        limitations=(
            "Endpoint concentration conflates production rate with reaction "
            "duration and loading; interpret with condition features."
        ),
    ),
    "mhet_release": _pet_target(
        id="mhet_release",
        name="MHET release",
        description=(
            "Reported concentration of mono(2-hydroxyethyl) terephthalate "
            "(MHET) released from PET polymer during enzymatic treatment."
        ),
        dimension="molar_concentration",
        canonical_unit="mM",
        supported_units=["M", "mM", "uM", "µM", "nM", "mmol/L", "umol/L", "nmol/L"],
        permitted_transformations=["identity", "log1p"],
        endpoint_aliases=[
            "mhet_concentration",
            "mhet concentration",
            "mhet_release",
            "mhet release",
            "mhet",
        ],
        eligibility_notes=(
            "Requires polymer-category PET and a molar concentration unit "
            "convertible to mM. MHET measured in oligomer-substrate assays "
            "(material_category != polymer) is ineligible for this target."
        ),
        scientific_interpretation=(
            "Intermediate product accumulation from PET polymer; MHET is "
            "also further hydrolysed to TPA, so release reflects net balance."
        ),
        limitations=(
            "Net accumulation, not gross production; sensitive to downstream "
            "MHETase-type activity and reaction duration."
        ),
    ),
}


def list_targets(*, enabled_only: bool = False) -> list[TargetDefinition]:
    return [t for t in TARGET_REGISTRY.values() if t.enabled or not enabled_only]


def get_target(target_id: str) -> TargetDefinition | None:
    return TARGET_REGISTRY.get(target_id)


def normalize_endpoint(endpoint: str | None) -> str:
    return " ".join(str(endpoint or "").strip().lower().replace("_", " ").split())


def map_endpoint(
    endpoint: str | None,
    *,
    substrate_abbreviation: str | None = None,
    material_category: str | None = None,
) -> tuple[TargetDefinition | None, str]:
    """Map a raw PAZy endpoint string to a target (or an exclusion reason)."""
    normalized = normalize_endpoint(endpoint)
    if not normalized:
        return None, "missing_endpoint"
    # 1. Exact alias match.
    for target in TARGET_REGISTRY.values():
        aliases = {normalize_endpoint(a) for a in target.endpoint_aliases}
        if normalized in aliases:
            return _check_eligibility(target, substrate_abbreviation, material_category)
    # 2. Documented contains-rules (order matters; ambiguity is rejected).
    has_tpa = "tpa" in normalized or "terephthalic" in normalized
    has_mhet = "mhet" in normalized
    has_mass_loss = "mass" in normalized and "loss" in normalized
    if has_tpa and has_mhet:
        return None, "ambiguous_endpoint_tpa_and_mhet"
    target_id: str | None = None
    if has_mass_loss:
        target_id = "pet_mass_loss"
    elif has_tpa and ("conc" in normalized or "release" in normalized):
        target_id = "tpa_release"
    elif has_mhet and ("conc" in normalized or "release" in normalized):
        target_id = "mhet_release"
    if target_id is None:
        return None, "no_target_definition_for_endpoint"
    return _check_eligibility(TARGET_REGISTRY[target_id], substrate_abbreviation, material_category)


def _check_eligibility(
    target: TargetDefinition,
    substrate_abbreviation: str | None,
    material_category: str | None,
) -> tuple[TargetDefinition | None, str]:
    allowed = {s.upper() for s in target.substrate_abbreviations}
    if substrate_abbreviation and substrate_abbreviation.upper() not in allowed:
        return None, f"substrate_not_supported:{substrate_abbreviation.upper()}"
    eligible_categories = {c.lower() for c in target.eligible_material_categories}
    if (
        material_category
        and eligible_categories
        and material_category.lower() not in eligible_categories
    ):
        return None, f"material_category_ineligible:{material_category}"
    return target, "eligible"
