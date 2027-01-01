"""Unit-aware normalization for prediction data.

Original values and units are preserved upstream; this layer only adds a
normalized value with an explicit, recorded conversion.  Rules:

- Conversions exist only within a physical dimension, except the explicitly
  requested mass-concentration → molar-concentration path using a known analyte
  molar mass.
- Unknown units are rejected (``unknown_unit``) — never inferred.
- Classified but non-convertible units are named (``non_convertible_unit``) and
  carry their dimension: rates and per-enzyme quantities are not concentrations.
- Dimension mismatches are rejected (``dimension_mismatch``).
- Percent-as-fraction conversion requires 0 <= value <= 1.
- Canonical units include percent, mM, hours, °C, mg/mL, µm, Da, and m²/g.

A few unit spellings are inherently ambiguous (for example ``nm`` can mean
nanomolar or nanometre).  The legacy molar interpretation remains the default
when no dimension is supplied.  Callers that know the physical dimension must
pass ``expected_dimension='length'`` (or the appropriate molar dimension); this
avoids silently reinterpreting a historical value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversionResult:
    ok: bool
    normalized_value: float | None
    canonical_unit: str | None
    dimension: str | None
    method: str
    reason: str = ""
    # Human-readable equivalence/provenance detail; the stable method identifier
    # above remains unchanged for existing artifacts and consumers.
    method_description: str = ""

    @property
    def method_id(self) -> str:
        """Stable machine identifier used by existing dataset artifacts."""

        return self.method.split(" | ", 1)[0]


def _norm_unit(unit: str | None) -> str:
    """Normalize typography without discarding the original unit upstream.

    Micro signs become ``u`` for lookup and superscripts become ordinary digits.
    Case is deliberately retained here; callers use it to distinguish common
    molar spellings (``nM``) from length spellings (``nm``) when possible.
    """

    text = str(unit or "").strip()
    text = text.replace("²", "2").replace("³", "3")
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
    "umol/ml": (
        "molar_concentration",
        1.0,
        "micromolar_per_ml_to_millimolar | µmol/mL = mmol/L = mM",
    ),
    "nmol/ml": ("molar_concentration", 0.001, "nanomolar_per_ml_to_millimolar"),
    "mmol/ml": ("molar_concentration", 1000.0, "millimolar_per_ml_to_millimolar"),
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
    "g/ml": ("mass_concentration", 1000.0, "gram_per_ml_to_mg_per_ml"),
    "ug/ml": ("mass_concentration", 0.001, "ug_per_ml_to_mg_per_ml"),
    "ug/l": ("mass_concentration", 0.000001, "microgram_per_litre_to_mg_per_ml"),
    "ng/ml": ("mass_concentration", 1e-6, "ng_per_ml_to_mg_per_ml"),
    # molar mass → canonical Da (numerically g/mol)
    "da": ("molar_mass", 1.0, "identity"),
    "g/mol": ("molar_mass", 1.0, "g_per_mol_to_da"),
    "kda": ("molar_mass", 1000.0, "kilodalton_to_da"),
    "mda": ("molar_mass", 1_000_000.0, "megadalton_to_da"),
    "kg/mol": ("molar_mass", 1000.0, "kg_per_mol_to_da"),
    # specific surface area → canonical m²/g
    "m2/g": ("specific_surface_area", 1.0, "identity"),
    "cm2/g": ("specific_surface_area", 0.0001, "cm2_per_g_to_m2_per_g"),
    "m2/kg": ("specific_surface_area", 0.001, "m2_per_kg_to_m2_per_g"),
    # Unambiguous length spelling.  The other length spellings share keys with
    # legacy molar units and are kept in _LENGTH_CONVERSIONS for context lookup.
    "cm": ("length", 10000.0, "centimetre_to_micrometre"),
}

# Length conversions are context-sensitive because nm/mm/um/m also have legacy
# molar meanings.  convert(..., expected_dimension='length') selects this map.
_LENGTH_CONVERSIONS: dict[str, tuple[str, float, str]] = {
    "nm": ("length", 0.001, "nanometre_to_micrometre"),
    "um": ("length", 1.0, "micrometre_identity"),
    "mm": ("length", 1000.0, "millimetre_to_micrometre"),
    "cm": ("length", 10000.0, "centimetre_to_micrometre"),
    "m": ("length", 1_000_000.0, "metre_to_micrometre"),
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
    "length": "µm",
    "molar_mass": "Da",
    "specific_surface_area": "m²/g",
}


def _lookup_entry(
    unit: str | None, *, expected_dimension: str | None = None
) -> tuple[tuple[str, float, str] | None, str]:
    """Return a conversion entry while respecting explicit physical context.

    ``nm``, ``mm``, ``um`` and ``m`` occur in both the legacy molar map and the
    length map.  An explicit expected dimension is authoritative.  Without one,
    the original molar mapping wins for backward compatibility.  A conventionally
    capitalized molar spelling (``nM``, ``uM``, ``mM``, ``M``) is never reinterpreted
    as a length merely because a length context was requested.
    """

    text = _norm_unit(unit)
    lower = text.lower()
    if expected_dimension == "length":
        # Capital M in these short spellings denotes molar concentration.
        if lower in {"m", "mm", "um", "nm"} and "M" in text:
            return _CONVERSIONS.get(lower), lower
        entry = _LENGTH_CONVERSIONS.get(lower)
        if entry is not None:
            return entry, lower
    entry = _CONVERSIONS.get(lower)
    if entry is None and lower in _LENGTH_CONVERSIONS:
        entry = _LENGTH_CONVERSIONS[lower]
    return entry, lower


def _canonical_matches(expected: str, canonical: str) -> bool:
    return _norm_unit(expected).lower() == _norm_unit(canonical).lower()


def dimension_of(unit: str | None, *, expected_dimension: str | None = None) -> str | None:
    text = _norm_unit(unit)
    lower = text.lower()
    if lower in {"c", "°c", "celsius", "degc", "k", "kelvin"}:
        return "temperature"
    entry, _ = _lookup_entry(text, expected_dimension=expected_dimension)
    if entry:
        return entry[0]
    classified = _NON_CONVERTIBLE.get(lower)
    return classified[0] if classified else None


def classify(unit: str | None) -> dict[str, str | bool | None]:
    """Describe a unit: dimension, whether it is convertible, and why not."""

    text = _norm_unit(unit)
    if not text:
        return {"unit": text, "dimension": None, "convertible": False, "reason": "missing_unit"}
    lower = text.lower()
    # Resolve classified-but-non-convertible units as well as convertible ones.
    # Looking only at _lookup_entry here would incorrectly report them as unknown.
    dimension = dimension_of(text)
    if dimension is None:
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
        "dimension": dimension,
        "convertible": True,
        "reason": "convertible_within_dimension",
    }


def convert(
    value: float | None,
    unit: str | None,
    *,
    expected_dimension: str | None = None,
    expected_canonical_unit: str | None = None,
    molar_mass_g_mol: float | None = None,
) -> ConversionResult:
    """Convert ``value`` to its canonical unit with explicit provenance.

    The only cross-dimension path is mass concentration → molar concentration
    when both ``expected_dimension='molar_concentration'`` and a positive
    ``molar_mass_g_mol`` are supplied.  The reverse path is deliberately not
    implemented: callers must provide the analyte/protein identity and record a
    separate governed derivation rather than guessing one here.
    """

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
    entry, lower = _lookup_entry(text, expected_dimension=expected_dimension)
    if entry is None:
        classified = _NON_CONVERTIBLE.get(lower)
        if classified is not None:
            return ConversionResult(
                False, None, None, classified[0], "none", f"non_convertible_unit:{unit}"
            )
        return ConversionResult(False, None, None, None, "none", f"unknown_unit:{unit}")
    dimension, factor, method = entry

    # Sanctioned cross-dimension conversion: mg/mL → mg/L → mM using MW in g/mol.
    if expected_dimension == "molar_concentration" and dimension == "mass_concentration":
        if expected_canonical_unit and not _canonical_matches(expected_canonical_unit, "mM"):
            return ConversionResult(
                False, None, None, dimension, "none", "unsupported_canonical_unit"
            )
        if molar_mass_g_mol is None:
            # Preserve the old rejection behavior when no analyte MW is available.
            return ConversionResult(False, None, None, dimension, "none", "dimension_mismatch")
        try:
            molar_mass = float(molar_mass_g_mol)
        except (TypeError, ValueError):
            return ConversionResult(False, None, None, dimension, "none", "invalid_molar_mass")
        if not math.isfinite(molar_mass) or molar_mass <= 0.0:
            return ConversionResult(False, None, None, dimension, "none", "invalid_molar_mass")
        mg_ml = float(value) * factor
        mg_per_l = mg_ml * 1000.0
        mm = mg_per_l / molar_mass
        return ConversionResult(
            True,
            mm,
            "mM",
            "molar_concentration",
            f"mass_to_molar_via_molar_mass_{molar_mass_g_mol}",
        )

    if expected_dimension and dimension != expected_dimension:
        return ConversionResult(False, None, None, dimension, "none", "dimension_mismatch")
    canonical = _CANONICAL_UNIT[dimension]
    if expected_canonical_unit and not _canonical_matches(expected_canonical_unit, canonical):
        return ConversionResult(False, None, None, dimension, "none", "unsupported_canonical_unit")
    if method == "fraction_to_percent" and not (0.0 <= float(value) <= 1.0):
        return ConversionResult(False, None, canonical, dimension, method, "fraction_out_of_range")
    method_description = (
        "µmol/mL = mmol/L = mM"
        if lower == "umol/ml" and dimension == "molar_concentration"
        else ""
    )
    return ConversionResult(
        True,
        float(value) * factor,
        canonical,
        dimension,
        method,
        method_description=method_description,
    )


def normalize_duration(value: float | None, unit: str | None) -> ConversionResult:
    return convert(value, unit, expected_dimension="time")


def normalize_temperature(value: float | None, unit: str | None = "C") -> ConversionResult:
    return convert(value, unit or "C", expected_dimension="temperature")
