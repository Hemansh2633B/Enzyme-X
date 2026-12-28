"""Formal prediction-target registry (Phase 3 §4).

A *target* is one precisely-defined experimental property for one substrate
class — e.g. PET mass loss (%) and TPA release (mM) are different targets
with different eligibility rules, units, and limitations. Endpoints are
never merged across targets. The registry is code-defined (single source
of truth) and mirrored into the `prediction_targets` table by the service.

Endpoint mapping policy (auditable, in order):
1. Exact match against an *enabled* target's normalized alias list.
2. Documented contains-rules (mass+loss → pet_mass_loss; tpa+conc/release
   → tpa_release; mhet+conc/release → mhet_release; tpa+mhet **with an
   explicit sum marker** → aromatic_release_total).
3. Otherwise unmapped → excluded with reason (never guessed).

WP2 added `aromatic_release_total` (a *new* target, never merged into
`tpa_release`/`mhet_release`): an endpoint that mentions both products is only
eligible when the endpoint itself says it is a sum ("total", "sum", "+",
"aromatic"). An endpoint that merely mentions both stays
`ambiguous_endpoint_tpa_and_mhet` — recovering those needs the row-level
check that both components are reported separately
(`docs/science/WP2_ENDPOINT_RECOVERY_REPORT.md`).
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
            "weight_loss",
            "conversion_percent",
            "conversion %",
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
    # -- WP2: new governed targets. Registered separately; never merged. ------------------
    "aromatic_release_total": _pet_target(
        id="aromatic_release_total",
        name="Total aromatic product release (TPA + MHET [+ BHET])",
        description=(
            "Sum of the molar amounts of the aromatic hydrolysis products released from PET "
            "polymer (terephthalic acid + mono(2-hydroxyethyl) terephthalate [+ bis(2-"
            "hydroxyethyl) terephthalate]), expressed as a molar concentration. Only used where "
            "the source reports the components or states that the endpoint is a sum."
        ),
        dimension="molar_concentration",
        canonical_unit="mM",
        supported_units=["M", "mM", "uM", "µM", "nM", "mmol/L", "umol/L", "umol/mL"],
        permitted_transformations=["identity", "log1p"],
        endpoint_aliases=[
            "total_aromatic_release",
            "total aromatic release",
            "tpa+mhet",
            "tpa + mhet",
            "tpa_mhet_sum",
            "sum of tpa and mhet",
            "total aromatic products",
            "aromatic_products_total",
        ],
        eligibility_notes=(
            "Eligible only when the endpoint is explicitly a sum (alias, or the words total/"
            "sum/'+' alongside both product names) AND the row's unit is molar. An endpoint that "
            "merely mentions TPA and MHET stays excluded as ambiguous: the two products have "
            "different molar masses and an unstated mixture cannot be summed without inventing "
            "weights."
        ),
        scientific_interpretation=(
            "Total ester-bond hydrolysis of the polymer backbone, robust to the TPA/MHET split "
            "being set by sampling time and MHETase-type follow-on activity."
        ),
        limitations=(
            "Mixing studies that report TPA only, MHET only and the sum makes the target's "
            "denominator vary by publication; report the component coverage per row and never "
            "impute a missing component as zero."
        ),
    ),
    # Registered for the PAZy endpoint survey but NOT enabled: no real PAZy endpoint string for
    # these has been audited in this checkout (no corpus). Enabling them is a decision that
    # follows `enzyme-x prediction data endpoint-audit` on a host with the database.
    "melting_temperature": _pet_target(
        id="melting_temperature",
        name="Melting temperature (Tm)",
        description=(
            "Apparent melting temperature of the enzyme under the reported conditions, in °C "
            "(auxiliary endpoint; not a PET-degradation measurement)."
        ),
        dimension="temperature",
        canonical_unit="C",
        supported_units=["C", "°C", "K"],
        permitted_transformations=["identity"],
        endpoint_aliases=["tm", "t_m", "melting_temperature", "melting temperature"],
        eligibility_notes=(
            "Disabled: registered so the endpoint audit can recognise the strings, but no PAZy "
            "endpoint has been audited against it yet. Enabling requires the audit output."
        ),
        scientific_interpretation=(
            "Thermostability proxy; assay conditions (buffer, pH, dye) differ."
        ),
        limitations=(
            "Auxiliary endpoint; Tm is not activity and must never be a PET-degradation label."
        ),
        enabled=False,
    ),
    "optimal_temperature": _pet_target(
        id="optimal_temperature",
        name="Optimum temperature (Topt)",
        description="Temperature of maximum reported activity under the assay's own conditions.",
        dimension="temperature",
        canonical_unit="C",
        supported_units=["C", "°C", "K"],
        permitted_transformations=["identity"],
        endpoint_aliases=["topt", "t_opt", "optimal_temperature", "temperature_optimum"],
        eligibility_notes=(
            "Disabled for the same reason as melting_temperature: no audited endpoint strings."
        ),
        scientific_interpretation=(
            "Assay-dependent optimum, defined on the study's own temperature grid."
        ),
        limitations="Auxiliary endpoint; grid resolution differs per study.",
        enabled=False,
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
        if not target.enabled:
            continue
        aliases = {normalize_endpoint(a) for a in target.endpoint_aliases}
        if normalized in aliases:
            return _check_eligibility(target, substrate_abbreviation, material_category)
    # 2. Documented contains-rules (order matters; ambiguity is rejected).
    has_tpa = "tpa" in normalized or "terephthalic" in normalized
    has_mhet = "mhet" in normalized
    has_mass_loss = "mass" in normalized and "loss" in normalized
    # A sum must be *stated*: "total", "sum", "+", or the aromatic-products wording.
    has_sum_marker = (
        "total" in normalized
        or "sum" in normalized
        or "+" in normalized
        or "aromatic" in normalized
    )
    target_id: str | None = None
    if has_tpa and has_mhet:
        if not has_sum_marker:
            return None, "ambiguous_endpoint_tpa_and_mhet"
        target_id = "aromatic_release_total"
    elif has_mass_loss:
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
