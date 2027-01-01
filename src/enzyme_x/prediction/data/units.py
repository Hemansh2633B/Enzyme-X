"""Unit-aware normalization (Phase 3 §4.2).

Original values/units are always preserved upstream; this layer only
*adds* a normalized value with an explicit, recorded conversion. Rules:

- Conversions exist only within a physical dimension.
- Unknown units are rejected (`unknown_unit`) — never inferred.
- *Classified but non-convertible* units are named (`non_convertible_unit`) and carry their
  dimension: rate-type and per-enzyme-quantity units are real measurements, they are simply not
  concentrations. Naming the dimension is what lets the endpoint audit say "this is a rate"
  instead of "unknown" (WP2).
- Dimension mismatches are rejected (`dimension_mismatch`).
- Percent-as-fraction conversion requires 0 <= value <= 1.
- Canonical units: percent, mM (molar concentration), hours (time),
  °C (temperature), mg/mL (mass concentration).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConversionResult:
    ok: bool
    normalized_value: float | None
    canonical_unit: str | None
    dimension: str | None
    method: str
    reason: str = ""


def _norm_unit(unit: str | None) -> str:
    text = str(unit or "").strip()
    # Canonicalize micro sign variants and case for lookup, keep dimension logic explicit.
    text = text.replace("µ", "u").replace("μ", "u")
    return text


# unit (normalized lowercase) -> (dimension, factor_to_canonical, method)
_CONVERSIONS: dict[str, tuple[str, float, str]] = {
    # percent dimension → canonical percent
    "%": ("percent", 1.0, "identity"),
    "percent": ("percent", 1.0, "identity"),
    "pct": ("percent", 1.0, "identity"),
    "fraction": ("percent", 100.0, "fraction_to_percent"),
    "ratio": ("percent", 100.0, "fraction_to_percent"),
    "proportion": ("percent", 100.0, "fraction_to_percent"),
    # molar concentration → canonical mM
    "m": ("molar_concentration", 1000.0, "molar_to_millimolar"),
    "mm": ("molar_concentration", 1.0, "identity"),
    "um": ("molar_concentration", 0.001, "micromolar_to_millimolar"),
    "nm": ("molar_concentration", 1e-6, "nanomolar_to_millimolar"),
    "mol/l": ("molar_concentration", 1000.0, "molar_to_millimolar"),
    "mmol/l": ("molar_concentration", 1.0, "identity"),
    "umol/l": ("molar_concentration", 0.001, "micromolar_to_millimolar"),
    # Exact string seen as `unknown_unit:µmol/mL` in the tpa_release build
    # (TPA_DATASET_FORENSICS §2.1): µmol/mL is µmol per millilitre = mmol per litre = mM.
    "umol/ml": ("molar_concentration", 1.0, "micromolar_per_ml_to_millimolar"),
    "nmol/l": ("molar_concentration", 1e-6, "nanomolar_to_millimolar"),
    # time → canonical hours
    "h": ("time", 1.0, "identity"),
    "hr": ("time", 1.0, "identity"),
    "hrs": ("time", 1.0, "identity"),
    "hour": ("time", 1.0, "identity"),
    "hours": ("time", 1.0, "identity"),
    "min": ("time", 1.0 / 60.0, "minutes_to_hours"),
    "mins": ("time", 1.0 / 60.0, "minutes_to_hours"),
    "minute": ("time", 1.0 / 60.0, "minutes_to_hours"),
    "minutes": ("time", 1.0 / 60.0, "minutes_to_hours"),
    "s": ("time", 1.0 / 3600.0, "seconds_to_hours"),
    "sec": ("time", 1.0 / 3600.0, "seconds_to_hours"),
    "seconds": ("time", 1.0 / 3600.0, "seconds_to_hours"),
    "d": ("time", 24.0, "days_to_hours"),
    "day": ("time", 24.0, "days_to_hours"),
    "days": ("time", 24.0, "days_to_hours"),
    "week": ("time", 168.0, "weeks_to_hours"),
    "weeks": ("time", 168.0, "weeks_to_hours"),
    # mass concentration → canonical mg/mL
    "mg/ml": ("mass_concentration", 1.0, "identity"),
    "mg/l": ("mass_concentration", 0.001, "mg_per_litre_to_mg_per_ml"),
    "g/l": ("mass_concentration", 1.0, "g_per_litre_to_mg_per_ml"),
    "ug/ml": ("mass_concentration", 0.001, "ug_per_ml_to_mg_per_ml"),
    "ng/ml": ("mass_concentration", 1e-6, "ng_per_ml_to_mg_per_ml"),
}

# Units that are dimensionally meaningful but deliberately NOT convertible to any target's
# canonical unit. Naming them is an audit improvement, not a conversion: a rate stays a rate.
_NON_CONVERTIBLE: dict[str, tuple[str, str]] = {
    # mol product per mol enzyme — an enzyme-normalised yield, dimensionless-per-enzyme quantity.
    "mmol/mol enzyme": (
        "molar_per_enzyme_amount",
        "enzyme-normalised molar yield; needs the enzyme concentration to become a concentration",
    ),
    "mol/mol enzyme": (
        "molar_per_enzyme_amount",
        "enzyme-normalised molar yield; needs the enzyme concentration to become a concentration",
    ),
    # mg terephthalic-acid-equivalents per hour per mg enzyme — a mass-specific rate.
    "mg taeq h^-1 mg enzyme^-1": (
        "mass_rate_per_enzyme_mass",
        "mass-specific reaction rate; report as a rate endpoint, never as a concentration",
    ),
    "mg taeq h-1 mg enzyme-1": (
        "mass_rate_per_enzyme_mass",
        "mass-specific reaction rate; report as a rate endpoint, never as a concentration",
    ),
    # A bare mass with no basis (per litre? per gram of material?) is not a concentration.
    "mg": ("mass_unspecified", "mass without a basis volume or material amount"),
    "ug": ("mass_unspecified", "mass without a basis volume or material amount"),
}

_CANONICAL_UNIT = {
    "percent": "percent",
    "molar_concentration": "mM",
    "time": "hours",
    "temperature": "C",
    "mass_concentration": "mg/mL",
}


def dimension_of(unit: str | None) -> str | None:
    text = _norm_unit(unit).lower()
    if text in {"c", "°c", "celsius", "degc", "k", "kelvin"}:
        return "temperature"
    entry = _CONVERSIONS.get(text)
    if entry:
        return entry[0]
    classified = _NON_CONVERTIBLE.get(text)
    return classified[0] if classified else None


def classify(unit: str | None) -> dict[str, str | bool | None]:
    """Describe a unit: dimension, whether it is convertible, and why not."""

    text = _norm_unit(unit)
    if not text:
        return {"unit": text, "dimension": None, "convertible": False, "reason": "missing_unit"}
    lower = text.lower()
    if dimension_of(lower) is None:
        return {
            "unit": text,
            "dimension": None,
            "convertible": False,
            "reason": f"unknown_unit:{text}",
        }
    if lower in _NON_CONVERTIBLE:
        return {
            "unit": text,
            "dimension": _NON_CONVERTIBLE[lower][0],
            "convertible": False,
            "reason": _NON_CONVERTIBLE[lower][1],
        }
    return {
        "unit": text,
        "dimension": dimension_of(lower),
        "convertible": True,
        "reason": "convertible_within_dimension",
    }


def convert(
    value: float | None,
    unit: str | None,
    *,
    expected_dimension: str | None = None,
    expected_canonical_unit: str | None = None,
) -> ConversionResult:
    """Convert ``value`` (in ``unit``) to the canonical unit of its dimension."""
    if value is None:
        return ConversionResult(False, None, None, None, "none", "missing_value")
    text = _norm_unit(unit)
    if not text:
        return ConversionResult(False, None, None, None, "none", "missing_unit")
    lower = text.lower()
    # Temperature handled separately (affine K→C).
    if lower in {"k", "kelvin"}:
        dim = "temperature"
        if expected_dimension and expected_dimension != dim:
            return ConversionResult(False, None, None, dim, "none", "dimension_mismatch")
        return ConversionResult(True, float(value) - 273.15, "C", dim, "kelvin_to_celsius")
    if lower in {"c", "°c", "celsius", "degc"}:
        dim = "temperature"
        if expected_dimension and expected_dimension != dim:
            return ConversionResult(False, None, None, dim, "none", "dimension_mismatch")
        return ConversionResult(True, float(value), "C", dim, "identity")
    entry = _CONVERSIONS.get(lower)
    if entry is None:
        classified = _NON_CONVERTIBLE.get(lower)
        if classified is not None:
            return ConversionResult(
                False, None, None, classified[0], "none", f"non_convertible_unit:{unit}"
            )
        return ConversionResult(False, None, None, None, "none", f"unknown_unit:{unit}")
    dimension, factor, method = entry
    if expected_dimension and dimension != expected_dimension:
        return ConversionResult(False, None, None, dimension, "none", "dimension_mismatch")
    canonical = _CANONICAL_UNIT[dimension]
    # Only mM canonical is supported for molar targets today.
    if (
        expected_canonical_unit
        and dimension == "molar_concentration"
        and expected_canonical_unit != "mM"
    ):
        return ConversionResult(False, None, None, dimension, "none", "unsupported_canonical_unit")
    if method == "fraction_to_percent" and not (0.0 <= float(value) <= 1.0):
        return ConversionResult(False, None, canonical, dimension, method, "fraction_out_of_range")
    return ConversionResult(True, float(value) * factor, canonical, dimension, method)


def normalize_duration(value: float | None, unit: str | None) -> ConversionResult:
    return convert(value, unit, expected_dimension="time")


def normalize_temperature(value: float | None, unit: str | None = "C") -> ConversionResult:
    return convert(value, unit or "C", expected_dimension="temperature")
