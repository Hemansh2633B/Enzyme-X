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

Rate and endpoint datasets are alternative targets — never train on both as
independent rows in one dataset.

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
    # Concentration targets can declare a governed default; rate targets use
    # rate_of/rate_requires to derive one base endpoint without blending.
    default_transformation: str | None = None
    molar_mass_g_mol: float | None = None
    rate_of: str | None = None
    rate_requires: tuple[str, ...] = ()
    endpoint_aliases: list[str] = Field(default_factory=list)
    # Material categories eligible for this target. Oligomer assays are
    # never eligible for polymer-degradation targets (Phase 1 invariant).
    eligible_material_categories: list[str] = Field(default_factory=list)
    eligibility_notes: str = ""
    scientific_interpretation: str = ""
    limitations: str = ""
    enabled: bool = True


RATE_TARGET_GOVERNANCE_NOTE = (
    "Rate and endpoint datasets are alternative targets — never train on both as independent "
    "rows in one dataset."
)

RATE_DERIVATION_FORMULAS: dict[str, str] = {
    "tpa_release_rate": "tpa_release_mM / duration_hours",
    "tpa_per_enzyme_rate": (
        "tpa_release_mM / duration_hours / enzyme_loading_mg_ml"
    ),
    "mhet_release_rate": "mhet_release_mM / duration_hours",
    "pet_mass_loss_rate": "pet_mass_loss_percent / duration_hours",
}


def rate_derivation_formula(target: TargetDefinition) -> str | None:
    return RATE_DERIVATION_FORMULAS.get(target.id) if target.rate_of else None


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
        default_transformation="identity",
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
        supported_units=[
            "M",
            "mM",
            "uM",
            "µM",
            "nM",
            "mmol/L",
            "umol/L",
            "nmol/L",
            "mg/L",
            "mg/mL",
            "ug/L",
            "ug/l",
            "ug/mL",
            "g/L",
            "g/mL",
            "g/ml",
            "umol/mL",
            "umol/ml",
            "µmol/mL",
            "µmol/ml",
            "nmol/mL",
            "nmol/ml",
            "mmol/mL",
            "mmol/ml",
        ],
        permitted_transformations=["identity", "log1p"],
        default_transformation="log1p",
        molar_mass_g_mol=166.13,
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
            "Requires polymer-category PET and a concentration unit convertible "
            "to mM. Mass units convert through the fixed TPA molar mass "
            "166.13 g/mol; the mass_to_molar_via_molar_mass_166.13 method is "
            "recorded in row and manifest provenance."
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
        supported_units=[
            "M",
            "mM",
            "uM",
            "µM",
            "nM",
            "mmol/L",
            "umol/L",
            "nmol/L",
            "mg/L",
            "mg/mL",
            "ug/L",
            "ug/l",
            "ug/mL",
            "g/L",
            "g/mL",
            "g/ml",
            "umol/mL",
            "umol/ml",
            "µmol/mL",
            "µmol/ml",
            "nmol/mL",
            "nmol/ml",
            "mmol/mL",
            "mmol/ml",
        ],
        permitted_transformations=["identity", "log1p"],
        default_transformation="log1p",
        molar_mass_g_mol=194.18,
        endpoint_aliases=[
            "mhet_concentration",
            "mhet concentration",
            "mhet_release",
            "mhet release",
            "mhet",
        ],
        eligibility_notes=(
            "Requires polymer-category PET and a concentration unit convertible "
            "to mM. Mass units convert through the fixed MHET molar mass "
            "194.18 g/mol (C10H10O5), with the method recorded in provenance. "
            "MHET measured in oligomer-substrate assays is ineligible."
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
    # Rate targets are derived views of one base endpoint, never additional raw
    # endpoint aliases.  They remain separate dataset targets and are never blended.
    "tpa_release_rate": _pet_target(
        id="tpa_release_rate",
        name="TPA release rate",
        description="TPA molar concentration accumulated per reported reaction hour.",
        dimension="molar_concentration_per_time",
        canonical_unit="mM/h",
        supported_units=[],
        permitted_transformations=["identity"],
        default_transformation="identity",
        rate_of="tpa_release",
        rate_requires=("duration_hours",),
        endpoint_aliases=[],
        eligibility_notes=(
            "Derived only from tpa_release with a positive reported duration. "
            "Missing duration is excluded as missing_duration_for_rate."
        ),
        scientific_interpretation="Rate derived from one TPA endpoint; not a blended endpoint.",
        limitations="Requires a positive duration and retains the base TPA provenance.",
    ),
    "tpa_per_enzyme_rate": _pet_target(
        id="tpa_per_enzyme_rate",
        name="TPA release rate per enzyme loading",
        description="TPA molar release rate normalized by mass-concentration enzyme loading.",
        dimension="molar_concentration_per_massconc_time",
        canonical_unit="mM/h per mg/mL",
        supported_units=[],
        permitted_transformations=["identity"],
        default_transformation="identity",
        rate_of="tpa_release",
        rate_requires=("duration_hours", "enzyme_loading_mg_ml"),
        endpoint_aliases=[],
        eligibility_notes=(
            "Derived only from tpa_release with positive duration and a present, positive "
            "enzyme_loading_mg_ml value. Molar loading alone is not substituted for mass loading."
        ),
        scientific_interpretation="TPA rate per mg/mL enzyme loading from one base endpoint.",
        limitations="Missing or non-positive mass loading is excluded, never imputed.",
    ),
    "mhet_release_rate": _pet_target(
        id="mhet_release_rate",
        name="MHET release rate",
        description="MHET molar concentration accumulated per reported reaction hour.",
        dimension="molar_concentration_per_time",
        canonical_unit="mM/h",
        supported_units=[],
        permitted_transformations=["identity"],
        default_transformation="identity",
        rate_of="mhet_release",
        rate_requires=("duration_hours",),
        endpoint_aliases=[],
        eligibility_notes=(
            "Derived only from mhet_release with a positive reported duration. "
            "Missing duration is excluded as missing_duration_for_rate."
        ),
        scientific_interpretation="Rate derived from one MHET endpoint; not a blended endpoint.",
        limitations="Requires a positive duration and retains the base MHET provenance.",
    ),
    "pet_mass_loss_rate": _pet_target(
        id="pet_mass_loss_rate",
        name="PET mass-loss rate",
        description="PET percent mass loss accumulated per reported reaction hour.",
        dimension="percent_per_time",
        canonical_unit="%/h",
        supported_units=[],
        permitted_transformations=["identity"],
        default_transformation="identity",
        rate_of="pet_mass_loss",
        rate_requires=("duration_hours",),
        endpoint_aliases=[],
        eligibility_notes=(
            "Derived only from pet_mass_loss with a positive reported duration. "
            "Missing duration is excluded as missing_duration_for_rate."
        ),
        scientific_interpretation="Mass-loss rate derived from one PET mass-loss endpoint.",
        limitations="Requires a positive duration; mass loss and soluble products stay distinct.",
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


def resolve_target_transform(
    target: TargetDefinition | None, requested: str
) -> str:
    """Resolve ``auto`` without changing an explicitly requested transform.

    The registry default is preferred; if a target has none, its first
    permitted transform is used.  Missing target metadata safely falls back to
    identity for old artifacts.
    """

    if requested != "auto":
        return requested
    if target is None:
        return "identity"
    return target.default_transformation or (
        target.permitted_transformations[0]
        if target.permitted_transformations
        else "identity"
    )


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
        # Rate definitions are derived dataset targets, not raw endpoint aliases.
        if not target.enabled or target.rate_of:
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
