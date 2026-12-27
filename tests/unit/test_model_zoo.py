"""Model registry tests (Phase 3): identity, gating, honest failures."""

from __future__ import annotations

import importlib
import sys

import pytest

from enzyme_x.core.exceptions import EnzymeXError, ModelNotInstalledError
from enzyme_x.model_zoo import create_adapter, get_model_card, list_model_cards, probe_model
from enzyme_x.model_zoo.esmc import ESMCAdapter


def test_existing_models_registered() -> None:
    keys = {c.key for c in list_model_cards()}
    for expected in ("esm2", "esm2-650m", "prot_t5", "saprot", "fixture-test"):
        assert expected in keys
    assert get_model_card("ESMC-300m") is not None  # keys are case-insensitive


def test_esmc_cards_are_gated_not_verified() -> None:
    for key in ("esmc-300m", "esmc-600m", "esmc-6b"):
        card = get_model_card(key)
        assert card is not None
        assert card.status == "implemented-gated"
        assert card.verified_here is False
        assert card.hidden_size in {960, 1152, 2560}


def test_esm3_and_amplify_are_honestly_not_integrated() -> None:
    for key in ("esm3-sm-open", "amplify"):
        card = get_model_card(key)
        assert card is not None
        assert card.status == "evaluated-not-integrated"
        with pytest.raises(EnzymeXError, match="evaluated-not-integrated"):
            create_adapter(key)


def test_structure_and_design_cards_present() -> None:
    families = {c.family for c in list_model_cards()}
    assert {"representation", "structure", "interaction", "design"} <= families
    assert get_model_card("openfold3").status == "implemented"  # type: ignore[union-attr]
    assert get_model_card("esmfold2").status == "implemented-gated"  # type: ignore[union-attr]
    assert (
        get_model_card("rfdiffusion").status == "evaluated-not-integrated"  # type: ignore[union-attr]
    )


def test_probe_reports_availability_without_downloads() -> None:
    probe = probe_model("openfold3")
    assert probe["key"] == "openfold3"
    assert "run_openfold" in probe["executables_available"]
    fixture_probe = probe_model("fixture-test")
    assert fixture_probe["ready"] is True


def test_esmc_load_fails_loudly_without_esm_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "esm", None)  # makes `import esm` raise ImportError
    adapter = ESMCAdapter("esmc-300m")
    with pytest.raises(ModelNotInstalledError, match="ESMC unavailable"):
        adapter.load()


def test_esmc_adapter_constructs_lazily() -> None:
    adapter = create_adapter("esmc-300m")
    assert isinstance(adapter, ESMCAdapter)
    metadata = adapter.model_metadata()
    assert metadata.model_name == "esmc-300m"
    assert metadata.hidden_size == 960


def test_fixture_adapter_still_creatable_via_registry() -> None:
    adapter = create_adapter("fixture-test")
    result = adapter.embed_sequence("MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP")
    assert result.dimension > 0


def test_unknown_model_rejected() -> None:
    with pytest.raises(EnzymeXError):
        probe_model("does-not-exist")
    with pytest.raises(EnzymeXError):
        create_adapter("does-not-exist")


def test_importlib_esm_roundtrip() -> None:
    # importlib is referenced by the adapter; ensure module imports cleanly.
    assert importlib.import_module("enzyme_x.model_zoo.esmc") is not None
