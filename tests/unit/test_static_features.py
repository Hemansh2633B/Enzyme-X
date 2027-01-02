"""Synthetic-only fixtures for explicit static feature calculations."""

from __future__ import annotations

import pytest

from enzyme_x.protein_intelligence.features.static import (
    family_reference_matches,
    find_sequence_motifs,
    geometry_features,
    motif_feature_set,
)


def test_geometry_uses_selected_atoms_and_preserves_missing() -> None:
    payload = geometry_features(
        {
            "ser": (0.0, 0.0, 0.0),
            "his": (3.0, 4.0, 0.0),
            "asp": (3.0, 4.0, 2.0),
            "acceptor": (0.0, 0.0, 4.0),
            "donor": (0.0, 0.0, 1.0),
        },
        ser_og="ser",
        his_ne2="his",
        asp_od2="asp",
        oxyanion_atoms=["acceptor"],
        oxyanion_donors=["donor"],
    )
    assert payload["features"]["ser_his_distance_angstrom"] == pytest.approx(5.0)
    assert payload["features"]["his_asp_distance_angstrom"] == pytest.approx(2.0)
    assert payload["features"]["oxyanion_hole.distance_angstrom"] == pytest.approx(3.0)
    assert all(payload["availability"].values())
    assert payload["metadata"]["catalytic_residues_inferred"] is False
    assert payload["metadata"]["experimental_validation"] is False

    missing = geometry_features(
        {"ser": (0.0, 0.0, 0.0)}, ser_og="ser", his_ne2="his", asp_od2="asp"
    )
    assert missing["features"]["ser_his_distance_angstrom"] is None
    assert missing["masks"]["ser_his_distance_angstrom"] is True
    assert missing["missing_atoms"] == ["asp", "his"]
    partial = geometry_features(
        {"ser": (0.0, 0.0, 0.0), "his": (3.0, 4.0, 0.0)},
        ser_og="ser",
        his_ne2="his",
        asp_od2="asp",
    )
    assert partial["features"]["ser_his_distance_angstrom"] == pytest.approx(5.0)
    assert partial["availability"]["ser_his_distance_angstrom"] is True
    assert partial["features"]["his_asp_distance_angstrom"] is None
    assert partial["masks"]["his_asp_distance_angstrom"] is True


def test_motifs_are_overlapping_and_wildcard_is_explicit() -> None:
    assert find_sequence_motifs("AAA", {"pair": "AA"}) == {"pair": [1, 2]}
    assert find_sequence_motifs("ASXXA", {"wild": "SXX"}) == {"wild": [2]}
    counts = motif_feature_set("AAA", {"pair": "AA"})
    assert counts["features"]["pair"] == 2.0
    assert counts["metadata"]["positions_1based"]["pair"] == [1, 2]
    missing = motif_feature_set(None, {"pair": "AA"})
    assert missing["features"]["pair"] is None
    assert missing["availability"]["pair"] is False
    assert missing["masks"]["pair"] is True
    no_match = motif_feature_set("CCC", {"pair": "AA"})
    assert no_match["features"]["pair"] == 0.0
    assert no_match["availability"]["pair"] is True
    with pytest.raises(ValueError, match="amino-acid"):
        find_sequence_motifs("AAA", {"bad": "A1"})


def test_family_matches_are_reference_bound_not_assignments() -> None:
    reference = "ACDEFGHIK"
    result = family_reference_matches(reference, {"fixture-parent": reference})
    assert result["status"] == "matches"
    assert result["matches"][0]["reference"] == "fixture-parent"
    assert result["matches"][0]["identity"] == pytest.approx(1.0)
    assert result["metadata"]["family_assignment"] is False
    assert family_reference_matches(reference, {})["status"] == "insufficient_data"
    assert family_reference_matches(reference, {"empty": ""})["status"] == "insufficient_data"
    assert family_reference_matches(reference, {"other": "YYYYYYYYY"})["status"] == "no_matches"
