"""Pinned embedding revisions: fail closed, reject moving refs, record a limitation."""

from __future__ import annotations

import json

import pytest

from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
from enzyme_x.protein_intelligence.embeddings.pinning import (
    InvalidPinError,
    UnpinnedModelError,
    load_pins,
    pin_status,
    pinned_revision,
    record_pin,
    revision_limitations,
    validate_revision,
)

MODEL = "facebook/esm2_t30_150M_UR50D"
COMMIT = "0f1b1a1c5b9a1c1f1a1c1b1e1d1c1b1a1f1e1d1c"


@pytest.mark.parametrize("placeholder", ["latest", "main", "HEAD", "", "  ", "none"])
def test_a_moving_reference_is_not_a_pin(placeholder: str) -> None:
    with pytest.raises(InvalidPinError):
        validate_revision(MODEL, placeholder)


def test_a_short_or_non_hex_revision_is_rejected() -> None:
    with pytest.raises(InvalidPinError):
        validate_revision(MODEL, "abc")  # too short to be a commit
    with pytest.raises(InvalidPinError):
        validate_revision(MODEL, "v1.0-model-weights")


def test_a_commit_hash_is_accepted() -> None:
    assert validate_revision(MODEL, COMMIT) == COMMIT
    assert validate_revision(MODEL, "0f1b1a1") == "0f1b1a1"


def test_the_shipped_pin_file_is_honest() -> None:
    payload = load_pins()
    assert payload["schema"] == "enzyme-x.model-pins/1"
    # Every pin in the repo is either a real commit hash or null; a branch name would be a lie.
    for model_id, entry in payload["models"].items():
        revision = entry.get("revision")
        if revision is not None:
            assert validate_revision(model_id, revision) == revision


def test_no_pin_fails_closed_unless_unpinned_is_allowed() -> None:
    pins = {"models": {MODEL: {"revision": None}}}
    with pytest.raises(UnpinnedModelError):
        pinned_revision(MODEL, pins=pins)
    assert pinned_revision(MODEL, pins=pins, allow_unpinned=True) is None


def test_a_recorded_pin_is_returned_and_written(tmp_path) -> None:
    path = tmp_path / "pins.json"
    record_pin(MODEL, COMMIT, source="huggingface-cli", path=path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["models"][MODEL]["revision"] == COMMIT
    assert payload["models"][MODEL]["source"] == "huggingface-cli"
    assert pinned_revision(MODEL, pins=load_pins(path)) == COMMIT
    rows = pin_status([MODEL], path=path)
    assert rows[0]["pinned"] is True and rows[0]["problem"] is None


def test_recording_a_moving_reference_is_refused(tmp_path) -> None:
    with pytest.raises(InvalidPinError):
        record_pin(MODEL, "latest", source="guess", path=tmp_path / "pins.json")
    assert not (tmp_path / "pins.json").exists()


def test_unpinned_status_carries_a_limitation_not_silence() -> None:
    assert revision_limitations(MODEL, "latest")
    assert "no fixed artifact" in revision_limitations(MODEL, None)[0]
    assert revision_limitations(MODEL, COMMIT) == []


def test_the_embedding_config_refuses_latest_and_unpinned_strict_runs() -> None:
    # Non-strict configs keep accepting loose revision strings (existing call sites), but the
    # provenance says plainly that nothing is pinned.
    loose = EmbeddingModelConfig(model_id=MODEL, revision="latest")
    assert loose.revision_limitations()
    with pytest.raises(ValueError, match="moving reference"):
        EmbeddingModelConfig(model_id=MODEL, revision="latest", strict_revision=True)
    with pytest.raises(ValueError, match="strict_revision"):
        EmbeddingModelConfig(model_id=MODEL, strict_revision=True)
    strict = EmbeddingModelConfig(model_id=MODEL, revision=COMMIT, strict_revision=True)
    assert strict.revision_limitations() == []
    unpinned = EmbeddingModelConfig(model_id=MODEL)
    assert "no fixed artifact" in unpinned.revision_limitations()[0]
    tagged = EmbeddingModelConfig(model_id=MODEL, revision="v1.0.0")
    assert tagged.revision_limitations(), "a tag can be moved, so it is not a pin"


def test_settings_can_require_pinning() -> None:
    from enzyme_x.config import Settings

    settings = Settings(
        environment="test",
        protein_model_id=MODEL,
        protein_require_pinned_revision=True,
    )
    with pytest.raises(ValueError, match="strict_revision"):
        EmbeddingModelConfig.from_settings(settings)
    pinned = EmbeddingModelConfig.from_settings(
        settings.model_copy(update={"protein_model_revision": COMMIT})
    )
    assert pinned.strict_revision is True and pinned.revision == COMMIT
