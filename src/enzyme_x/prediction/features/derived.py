"""Pure, row-wise derived condition features.

No statistic is fitted here: every result depends only on the current row and
its descriptors.  Missing/non-finite values propagate as ``None``; the feature
matrix and fold-local pipelines remain responsible for any later imputation.
"""

from __future__ import annotations

import math
from typing import Any

DERIVED_FEATURE_NAMES = [
    "log_duration_hours",
    "log_enzyme_loading_mg_ml",
    "enzyme_exposure_mg_ml_h",
    "enzyme_per_substrate",
    "substrate_per_enzyme",
    "temp_duration",
    "ph_minus_pi",
    "crystallinity_surface_proxy",
    "log_particle_size_um",
]


def _number(mapping: dict[str, Any] | None, key: str) -> float | None:
    if not mapping:
        return None
    value = mapping.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def log_duration_hours(conditions: dict[str, Any]) -> float | None:
    duration = _number(conditions, "duration_hours")
    return math.log(duration) if duration is not None and duration > 0.0 else None


def log_enzyme_loading_mg_ml(conditions: dict[str, Any]) -> float | None:
    loading = _number(conditions, "enzyme_loading_mg_ml")
    return math.log(loading) if loading is not None and loading > 0.0 else None


def enzyme_exposure_mg_ml_h(conditions: dict[str, Any]) -> float | None:
    loading = _number(conditions, "enzyme_loading_mg_ml")
    duration = _number(conditions, "duration_hours")
    if loading is None or duration is None or loading < 0.0 or duration < 0.0:
        return None
    # Zero is a real exposure, not a missing value; this operation has no division.
    return loading * duration


def enzyme_per_substrate(conditions: dict[str, Any]) -> float | None:
    enzyme = _number(conditions, "enzyme_loading_mg_ml")
    substrate = _number(conditions, "substrate_loading_mass_mg_ml")
    if (
        enzyme is None
        or substrate is None
        or enzyme < 0.0
        or substrate < 0.0
        or substrate == 0.0
    ):
        return None
    return enzyme / substrate


def substrate_per_enzyme(conditions: dict[str, Any]) -> float | None:
    enzyme = _number(conditions, "enzyme_loading_mg_ml")
    substrate = _number(conditions, "substrate_loading_mass_mg_ml")
    if (
        enzyme is None
        or substrate is None
        or enzyme < 0.0
        or substrate < 0.0
        or enzyme == 0.0
    ):
        return None
    return substrate / enzyme


def temp_duration(conditions: dict[str, Any]) -> float | None:
    temperature = _number(conditions, "temperature_c")
    duration = _number(conditions, "duration_hours")
    if temperature is None or duration is None or duration < 0.0:
        return None
    return temperature * duration


def ph_minus_pi(
    conditions: dict[str, Any], descriptors: dict[str, Any] | None = None
) -> float | None:
    ph = _number(conditions, "ph")
    theoretical_pi = _number(descriptors, "theoretical_pi")
    if ph is None or theoretical_pi is None:
        return None
    return ph - theoretical_pi


def crystallinity_surface_proxy(conditions: dict[str, Any]) -> float | None:
    crystallinity = _number(conditions, "crystallinity_percent")
    surface_area = _number(conditions, "surface_area_m2_g")
    if (
        crystallinity is None
        or surface_area is None
        or crystallinity < 0.0
        or surface_area < 0.0
    ):
        return None
    return crystallinity * surface_area


def log_particle_size_um(conditions: dict[str, Any]) -> float | None:
    particle_size = _number(conditions, "particle_size_um")
    return math.log(particle_size) if particle_size is not None and particle_size > 0.0 else None


def derive_features(
    conditions: dict[str, Any], descriptors: dict[str, Any] | None = None
) -> dict[str, float | None]:
    """Return all derived features for one row without mutating either input."""

    return {
        "log_duration_hours": log_duration_hours(conditions),
        "log_enzyme_loading_mg_ml": log_enzyme_loading_mg_ml(conditions),
        "enzyme_exposure_mg_ml_h": enzyme_exposure_mg_ml_h(conditions),
        "enzyme_per_substrate": enzyme_per_substrate(conditions),
        "substrate_per_enzyme": substrate_per_enzyme(conditions),
        "temp_duration": temp_duration(conditions),
        "ph_minus_pi": ph_minus_pi(conditions, descriptors),
        "crystallinity_surface_proxy": crystallinity_surface_proxy(conditions),
        "log_particle_size_um": log_particle_size_um(conditions),
    }


# Descriptive aliases for callers that prefer an explicit condition-oriented name.
def derive_condition_features(
    conditions: dict[str, Any], descriptors: dict[str, Any] | None = None
) -> dict[str, float | None]:
    return derive_features(conditions, descriptors)


def compute_derived_features(
    conditions: dict[str, Any], descriptors: dict[str, Any] | None = None
) -> dict[str, float | None]:
    return derive_features(conditions, descriptors)
