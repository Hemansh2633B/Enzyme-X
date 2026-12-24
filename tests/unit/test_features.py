"""Unit tests: physicochemical features + registry (Phase 2 §6)."""

from __future__ import annotations

import importlib.util

import pytest

from enzyme_x.core.enums import FeatureCategory
from enzyme_x.protein_intelligence.features.physicochemical import (
    extract_physicochemical_features,
)
from enzyme_x.protein_intelligence.features.registry import (
    FEATURE_REGISTRY,
    get_feature_definition,
)

SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"

requires_bio = pytest.mark.skipif(
    importlib.util.find_spec("Bio") is None,
    reason="Biopython not installed (uv sync --extra structure)",
)


@requires_bio
def test_standard_sequence_yields_full_schema() -> None:
    features = extract_physicochemical_features(SEQ)
    names = [f.name for f in features]
    # Consistent schema: no missing/duplicate descriptors, and every
    # extracted descriptor is registered. The registry additionally holds
    # three cross-stage definitions produced elsewhere (structure/embedding).
    assert len(names) == len(set(names))
    assert set(names) <= set(FEATURE_REGISTRY)
    assert set(FEATURE_REGISTRY) - set(names) == {
        "mean_plddt",
        "structure_coverage",
        "embedding_pooled",
    }
    by_name = {f.name: f for f in features}
    assert by_name["molecular_weight"].value is not None
    assert by_name["molecular_weight"].value > 0
    assert by_name["theoretical_pi"].value is not None
    assert by_name["gravy"].value is not None
    assert by_name["sequence_length"].value == 50
    # Amino-acid fractions sum to (approximately) one.
    total = sum(by_name[f"aa_fraction_{aa.lower()}"].value or 0.0 for aa in "ACDEFGHIKLMNPQRSTVWY")
    assert total == pytest.approx(1.0, abs=1e-9)


def test_every_feature_carries_provenance() -> None:
    for feature in extract_physicochemical_features(SEQ):
        assert feature.method
        assert feature.software
        assert feature.software_version
        assert feature.sequence_sha256
        assert feature.category is FeatureCategory.SEQUENCE_DESCRIPTOR


def test_ambiguous_sequence_nulls_protparam_with_note() -> None:
    features = extract_physicochemical_features("MKXAYBZ")
    by_name = {f.name: f for f in features}
    assert by_name["molecular_weight"].value is None
    assert by_name["molecular_weight"].note
    assert by_name["theoretical_pi"].value is None
    # Composition features still computable and honest.
    assert by_name["sequence_length"].value == 7
    assert by_name["aa_fraction_a"].value == pytest.approx(1 / 7)


def test_empty_sequence_yields_all_null_with_note() -> None:
    features = extract_physicochemical_features(None)
    by_name = {f.name: f for f in features}
    # Missing data stays missing (null), never zero-filled.
    assert by_name["sequence_length"].value is None
    assert by_name["sequence_length"].note == "no sequence available"
    assert by_name["molecular_weight"].value is None


def test_registry_definitions_are_typed_and_categorised() -> None:
    for definition in FEATURE_REGISTRY.values():
        assert definition.category in set(FeatureCategory)
        assert definition.extraction_method
    embedding_def = get_feature_definition("embedding_pooled")
    assert embedding_def is not None
    assert embedding_def.category is FeatureCategory.PROTEIN_EMBEDDING
    plddt_def = get_feature_definition("mean_plddt")
    assert plddt_def is not None
    assert plddt_def.category is FeatureCategory.STRUCTURAL_CONFIDENCE
    assert get_feature_definition("does_not_exist") is None


def test_biopython_unavailable_degrades_to_nulls(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("Bio"):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    features = extract_physicochemical_features(SEQ)
    by_name = {f.name: f for f in features}
    assert by_name["molecular_weight"].value is None
    assert by_name["molecular_weight"].note
    assert by_name["sequence_length"].value == 50
