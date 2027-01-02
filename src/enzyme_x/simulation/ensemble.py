"""Versioned, missing-aware summaries for computational ensembles.

This module contains only deterministic statistics.  It does not run BioEmu,
OpenMM, or any other engine and does not turn an empty ensemble into zero.
Real engine extraction remains subject to the Phase-3 environment gate.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

from enzyme_x.simulation.schemas import PROVENANCE_RECORD_TYPE

ENSEMBLE_SCHEMA_VERSION = "simulation.ensemble/2"


def summarize_numeric_values(values: Iterable[Any]) -> dict[str, Any]:
    """Summarize finite numeric observations without hiding missing values.

    ``sample_count`` counts finite numeric observations; ``missing_count``
    counts every other supplied item (including ``None``, NaN, infinity, and
    booleans).  The standard deviation is the *sample* SD (``ddof=1``) and is
    undefined for fewer than two observations, so it is returned as ``None``.
    """

    supplied = list(values)
    numeric: list[float] = []
    for value in supplied:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            numeric.append(number)
    count = len(numeric)
    return {
        "mean": statistics.fmean(numeric) if numeric else None,
        "sd": statistics.stdev(numeric) if count >= 2 else None,
        "sample_count": count,
        "missing_count": len(supplied) - count,
        "sd_available": count >= 2,
    }


def summarize_ensemble(features: Mapping[str, Iterable[Any]]) -> dict[str, Any]:
    """Return schema-v2 summaries keyed by the original feature name."""

    return {name: summarize_numeric_values(values) for name, values in sorted(features.items())}


def ensemble_schema_v2(features: Mapping[str, Iterable[Any]]) -> dict[str, Any]:
    """Build a computational-prediction payload for ensemble dispersion.

    The input mapping contains one iterable of observations per feature.  The
    output retains per-feature counts and masks; callers must supply the actual
    observations from a reviewed engine/fixture, not invented values.
    """

    summaries = summarize_ensemble(features)
    availability = {name: bool(summary["sample_count"]) for name, summary in summaries.items()}
    masks = {name: not available for name, available in availability.items()}
    return {
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "record_type": PROVENANCE_RECORD_TYPE,
        "features": summaries,
        "availability": availability,
        "masks": masks,
        "metadata": {
            "sd_method": "sample_stdev_ddof1",
            "missing_policy": "non_finite_and_non_numeric_are_missing_not_zero",
            "experimental_validation": False,
        },
    }


# Descriptive alias for callers that prefer an explicit dispersion name.
ensemble_dispersion = ensemble_schema_v2


__all__ = [
    "ENSEMBLE_SCHEMA_VERSION",
    "ensemble_dispersion",
    "ensemble_schema_v2",
    "summarize_ensemble",
    "summarize_numeric_values",
]
