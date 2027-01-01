"""Unit tests: target registry + unit normalization (Phase 3 §4)."""

from __future__ import annotations

import pytest

from enzyme_x.prediction.data.units import convert, dimension_of
from enzyme_x.prediction.targets.registry import get_target, list_targets, map_endpoint


def test_registry_defines_the_pet_targets() -> None:
    # WP2 added `aromatic_release_total` as a separate, governed target (an explicit-sum endpoint);
    # nothing was merged into the concentration targets.
    ids = {t.id for t in list_targets(enabled_only=True)}
    assert ids == {
        "pet_mass_loss",
        "tpa_release",
        "mhet_release",
        "aromatic_release_total",
        "tpa_release_rate",
        "tpa_per_enzyme_rate",
        "mhet_release_rate",
        "pet_mass_loss_rate",
    }
    assert get_target("pet_mass_loss").canonical_unit == "percent"
    assert get_target("tpa_release").dimension == "molar_concentration"
    assert get_target("unknown_target") is None


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("mass_loss_percent", "pet_mass_loss"),
        ("TPA_concentration", "tpa_release"),
        ("MHET_concentration", "mhet_release"),
        ("terephthalic acid concentration", "tpa_release"),
        ("pet mass loss %", "pet_mass_loss"),
    ],
)
def test_endpoint_mapping(endpoint: str, expected: str) -> None:
    target, reason = map_endpoint(
        endpoint, substrate_abbreviation="PET", material_category="polymer"
    )
    assert reason == "eligible"
    assert target is not None and target.id == expected


def test_oligomer_mhet_is_ineligible_for_polymer_target() -> None:
    target, reason = map_endpoint(
        "MHET_concentration", substrate_abbreviation="PET", material_category="oligomer"
    )
    assert target is None
    assert reason.startswith("material_category_ineligible")


def test_unmapped_and_ambiguous_endpoints_rejected() -> None:
    target, reason = map_endpoint(
        "enzyme_half_life", substrate_abbreviation="PET", material_category="polymer"
    )
    assert target is None and reason == "no_target_definition_for_endpoint"
    target, reason = map_endpoint(
        "TPA and MHET concentration",
        substrate_abbreviation="PET",
        material_category="polymer",
    )
    assert target is None and "ambiguous" in reason


def test_wrong_substrate_rejected() -> None:
    target, reason = map_endpoint(
        "mass_loss_percent", substrate_abbreviation="PLA", material_category="polymer"
    )
    assert target is None and reason.startswith("substrate_not_supported")


def test_unit_conversions_within_dimension() -> None:
    assert convert(
        140, "uM", expected_dimension="molar_concentration"
    ).normalized_value == pytest.approx(0.14)
    assert convert(
        0.002, "M", expected_dimension="molar_concentration"
    ).normalized_value == pytest.approx(2.0)
    assert convert(
        0.25, "fraction", expected_dimension="percent"
    ).normalized_value == pytest.approx(25.0)
    assert convert(2, "week", expected_dimension="time").normalized_value == pytest.approx(336.0)
    assert convert(1, "weeks", expected_dimension="time").normalized_value == pytest.approx(168.0)
    assert convert(90, "min", expected_dimension="time").normalized_value == pytest.approx(1.5)


def test_unknown_and_mismatched_units_rejected() -> None:
    result = convert(1.0, "furlong")
    assert not result.ok and result.reason.startswith("unknown_unit")
    result = convert(5.0, "mg/L", expected_dimension="molar_concentration")
    assert not result.ok and result.reason == "dimension_mismatch"
    result = convert(None, "mM")
    assert not result.ok and result.reason == "missing_value"


def test_fraction_out_of_range_rejected() -> None:
    result = convert(1.5, "fraction", expected_dimension="percent")
    assert not result.ok and result.reason == "fraction_out_of_range"


def test_dimension_detection() -> None:
    assert dimension_of("%") == "percent"
    assert dimension_of("µM") == "molar_concentration"
    assert dimension_of("hours") == "time"
    assert dimension_of("bananas") is None
