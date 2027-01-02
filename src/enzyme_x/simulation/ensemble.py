"""Versioned, missing-aware summaries for computational ensembles.

This module contains only deterministic statistics.  It does not run BioEmu,
OpenMM, or any other engine and does not turn an empty ensemble into zero.
Real engine extraction remains subject to the Phase-3 environment gate.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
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
        "provenance": {
            "record_type": PROVENANCE_RECORD_TYPE,
            "experimental_validation": False,
            "source": "ensemble_observations",
        },
    }


def validate_ensemble_payload(payload: Mapping[str, Any]) -> None:
    """Validate schema-v2 provenance, summaries, counts, and masks.

    Validation is deliberately strict at the trust boundary.  In particular,
    an availability flag can describe whether a feature has observations, but
    it must never be used to invent a mean or sample SD.
    """

    if not isinstance(payload, Mapping):
        raise ValueError("ensemble payload must be an object")
    if payload.get("schema_version") != ENSEMBLE_SCHEMA_VERSION:
        raise ValueError("ensemble payload has an unsupported schema version")
    if payload.get("record_type") != PROVENANCE_RECORD_TYPE:
        raise ValueError("ensemble output requires computational_prediction provenance")
    metadata = payload.get("metadata")
    provenance = payload.get("provenance")
    if metadata is None:
        metadata = {}
    if provenance is None:
        provenance = {}
    if not isinstance(metadata, Mapping) or not isinstance(provenance, Mapping):
        raise ValueError("ensemble metadata and provenance must be objects")
    if provenance.get("record_type") != PROVENANCE_RECORD_TYPE:
        raise ValueError("ensemble provenance has a non-computational record type")
    if (
        metadata.get("experimental_validation") is True
        or provenance.get("experimental_validation") is True
    ):
        raise ValueError("ensemble output cannot be experimentally validated")
    if (
        metadata.get("experimental_validation") is not False
        or provenance.get("experimental_validation") is not False
    ):
        raise ValueError(
            "ensemble output must explicitly declare experimental_validation=false"
        )
    features = payload.get("features")
    availability = payload.get("availability")
    masks = payload.get("masks")
    if features is None:
        features = {}
    if availability is None:
        availability = {}
    if masks is None:
        masks = {}
    if not all(isinstance(item, Mapping) for item in (features, availability, masks)):
        raise ValueError("ensemble features/availability/masks must be objects")
    if not (set(features) == set(availability) == set(masks)):
        raise ValueError("ensemble features, availability, and masks must name the same features")
    for name, summary in features.items():
        if not isinstance(name, str) or not name:
            raise ValueError("ensemble feature names must be non-empty strings")
        if not isinstance(summary, Mapping):
            raise ValueError(f"ensemble summary {name!r} must be an object")
        sample_count = summary.get("sample_count")
        missing_count = summary.get("missing_count")
        if (
            not isinstance(sample_count, int)
            or isinstance(sample_count, bool)
            or sample_count < 0
            or not isinstance(missing_count, int)
            or isinstance(missing_count, bool)
            or missing_count < 0
        ):
            raise ValueError(f"ensemble summary {name!r} has invalid counts")
        mean = summary.get("mean")
        sd = summary.get("sd")
        for statistic, value in (("mean", mean), ("sd", sd)):
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"ensemble {name}.{statistic} must be finite or None")
        if sample_count == 0 and (mean is not None or sd is not None):
            raise ValueError(f"empty ensemble {name!r} cannot have a numeric summary")
        if sample_count > 0 and mean is None:
            raise ValueError(f"non-empty ensemble {name!r} requires a numeric mean")
        if sample_count < 2 and sd is not None:
            raise ValueError(f"ensemble {name!r} with fewer than two samples cannot have an SD")
        if sample_count >= 2 and sd is None:
            raise ValueError(f"ensemble {name!r} with two or more samples requires an SD")
        sd_available = summary.get("sd_available")
        if not isinstance(sd_available, bool) or sd_available != (sample_count >= 2):
            raise ValueError(f"ensemble {name!r} has inconsistent SD availability")
        available = availability.get(name)
        missing = masks.get(name)
        if not isinstance(available, bool) or not isinstance(missing, bool):
            raise ValueError(f"ensemble {name!r} requires boolean availability/mask flags")
        if available != (sample_count > 0) or missing == available:
            raise ValueError(f"ensemble {name!r} has contradictory availability/mask flags")


def ensemble_row_features(extraction: Mapping[str, Any]) -> dict[str, Any]:
    """Project an ensemble payload into immutable dataset-row metadata.

    Mean and sample SD are the model values.  Counts and availability flags are
    retained for audit but are not included by the ensemble matrix block.
    """

    payload = extraction.get("ensemble")
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise ValueError("ensemble payload must be an object")
    if not payload:
        return {
            "ensemble_feature_names": [],
            "ensemble_record_type": PROVENANCE_RECORD_TYPE,
            "ensemble_provenance": {
                "status": "missing",
                "record_type": PROVENANCE_RECORD_TYPE,
                "experimental_validation": False,
            },
        }
    if extraction.get("record_type", PROVENANCE_RECORD_TYPE) != PROVENANCE_RECORD_TYPE:
        raise ValueError("ensemble row requires computational_prediction provenance")
    extraction_provenance = extraction.get("provenance")
    if extraction_provenance is None:
        extraction_provenance = {}
    if not isinstance(extraction_provenance, Mapping):
        raise ValueError("ensemble row provenance must be an object")
    if extraction_provenance.get("experimental_validation") is True:
        raise ValueError("ensemble output cannot be experimentally validated")
    if (
        extraction_provenance.get("record_type", PROVENANCE_RECORD_TYPE)
        != PROVENANCE_RECORD_TYPE
    ):
        raise ValueError("ensemble row provenance has a non-computational record type")
    validate_ensemble_payload(payload)
    summaries = payload.get("features") or {}
    names = sorted(summaries)
    provenance = dict(extraction_provenance)
    provenance.update(payload.get("provenance") or {})
    provenance.update(
        {
            "status": "loaded",
            "ensemble_schema_version": payload["schema_version"],
            "record_type": PROVENANCE_RECORD_TYPE,
            "experimental_validation": False,
        }
    )
    result: dict[str, Any] = {
        "ensemble_feature_names": names,
        "ensemble_record_type": PROVENANCE_RECORD_TYPE,
        "ensemble_provenance": provenance,
    }
    for name in names:
        summary = summaries[name]
        for statistic in ("mean", "sd"):
            value = summary.get(statistic)
            if statistic == "sd" and summary.get("sd_available") is not True:
                value = None
            present = value is not None
            key = f"ensemble_{name}.{statistic}"
            result[key] = float(value) if present else None
            result[f"ensemble_available_{name}.{statistic}"] = present
            result[f"ensemble_missing_{name}.{statistic}"] = not present
        result[f"ensemble_{name}.sample_count"] = int(summary["sample_count"])
        result[f"ensemble_{name}.missing_count"] = int(summary["missing_count"])
    return result


def _is_count_feature(name: str) -> bool:
    """Whether a name describes a count rather than a dispersion value."""

    lowered = name.lower()
    return lowered in {"num_samples", "sample_count"} or lowered.endswith(
        ("_count", ".count")
    )


def ensemble_feature_names(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return dispersion names eligible for the opt-in ensemble matrix.

    Count-like summaries (including ``num_samples``) stay in row/artifact
    metadata for audit, but are never promoted to model columns.
    """

    names: set[str] = set()
    for row in rows:
        block = row.get("ensemble") or {}
        declared = block.get("ensemble_feature_names") or []
        if isinstance(declared, (list, tuple)):
            names.update(
                str(name) for name in declared if not _is_count_feature(str(name))
            )
        for key in block:
            if not isinstance(key, str) or not key.startswith("ensemble_"):
                continue
            if key.startswith(("ensemble_available_", "ensemble_missing_")):
                continue
            if key.endswith((".mean", ".sd")):
                name = key[len("ensemble_") :].rsplit(".", 1)[0]
                if not _is_count_feature(name):
                    names.add(name)
    return sorted(names)


# Descriptive alias for callers that prefer an explicit dispersion name.
ensemble_dispersion = ensemble_schema_v2


__all__ = [
    "ENSEMBLE_SCHEMA_VERSION",
    "ensemble_dispersion",
    "ensemble_feature_names",
    "ensemble_row_features",
    "ensemble_schema_v2",
    "summarize_ensemble",
    "summarize_numeric_values",
    "validate_ensemble_payload",
]
