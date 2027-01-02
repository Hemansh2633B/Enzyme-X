"""Offline fixtures for schema-v2 ensemble dispersion (not engine evidence)."""

from __future__ import annotations

import math

import pytest

from enzyme_x.simulation.ensemble import (
    ENSEMBLE_SCHEMA_VERSION,
    ensemble_schema_v2,
    summarize_numeric_values,
)


def test_numeric_summary_uses_sample_sd_and_counts_missing() -> None:
    summary = summarize_numeric_values([1.0, 2.0, 3.0, None, math.nan, True])
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["sd"] == pytest.approx(1.0)
    assert summary["sample_count"] == 3
    assert summary["missing_count"] == 3
    assert summary["sd_available"] is True


def test_zero_and_single_observation_are_not_missing_or_zero_sd() -> None:
    zero = summarize_numeric_values([0.0])
    assert zero["mean"] == 0.0
    assert zero["sample_count"] == 1
    assert zero["sd"] is None
    assert zero["sd_available"] is False
    empty = summarize_numeric_values([])
    assert empty["mean"] is None
    assert empty["sd"] is None
    assert empty["sample_count"] == 0
    assert empty["missing_count"] == 0


def test_schema_v2_preserves_computational_provenance_and_masks() -> None:
    payload = ensemble_schema_v2({"distance": [2.0, 4.0], "empty": [None]})
    assert payload["schema_version"] == ENSEMBLE_SCHEMA_VERSION
    assert payload["record_type"] == "computational_prediction"
    assert payload["metadata"]["experimental_validation"] is False
    assert payload["features"]["distance"]["mean"] == pytest.approx(3.0)
    assert payload["features"]["distance"]["sd"] == pytest.approx(math.sqrt(2.0))
    assert payload["availability"] == {"distance": True, "empty": False}
    assert payload["masks"] == {"distance": False, "empty": True}
