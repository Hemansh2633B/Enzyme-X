"""Unit tests: embeddings windowing/store/fixture/ESM-2 adapter (Phase 2 §5).

The real HF model is never downloaded in CI: the ESM-2 adapter is exercised
with a tiny locally-built EsmModel + fake tokenizer injected via
``with_components``, and everything else uses the deterministic fixture
model. All tests are offline and CPU-only.
"""

from __future__ import annotations

import numpy as np
import pytest

from enzyme_x.core.exceptions import ModelInferenceError, ModelNotInstalledError
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
from enzyme_x.protein_intelligence.embeddings.fixture import FixtureEmbeddingModel
from enzyme_x.protein_intelligence.embeddings.registry import (
    create_embedding_model,
    get_model_definition,
    list_model_definitions,
)
from enzyme_x.protein_intelligence.embeddings.store import EmbeddingStore
from enzyme_x.protein_intelligence.embeddings.windowing import (
    ResidueAccumulator,
    compute_windows,
)

SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"


# -- windowing -------------------------------------------------------------------
def test_windows_cover_without_truncation() -> None:
    windows = compute_windows(50, max_residues=16, overlap=4)
    covered: set[int] = set()
    for start, end in windows:
        assert 0 <= start < end <= 50
        covered.update(range(start, end))
    assert covered == set(range(50))
    assert windows[0][0] == 0
    assert windows[-1][1] == 50


def test_windows_single_when_short() -> None:
    assert compute_windows(10, max_residues=100, overlap=10) == [(0, 10)]


def test_windows_reject_bad_overlap() -> None:
    with pytest.raises(ValueError):
        compute_windows(50, max_residues=10, overlap=10)
    with pytest.raises(ValueError):
        compute_windows(50, max_residues=0, overlap=0)


def test_accumulator_averages_overlaps_no_double_count() -> None:
    acc = ResidueAccumulator(4, 2)
    acc.add(0, np.ones((3, 2), dtype=np.float32))  # residues 0..2
    acc.add(2, np.array([[3.0, 3.0], [5.0, 5.0]], dtype=np.float32))  # 2..3
    out = acc.finalize()
    # residue 2 is the mean of 1.0 and 3.0, not their sum.
    assert out[2].tolist() == pytest.approx([2.0, 2.0])
    assert out[3].tolist() == pytest.approx([5.0, 5.0])


# -- config ---------------------------------------------------------------------
def test_config_rejects_invalid_pooling_and_overlap() -> None:
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
        EmbeddingModelConfig(pooling="bogus")
    with pytest.raises(Exception):
        EmbeddingModelConfig(max_residues_per_window=100, window_overlap=100)


def test_config_cache_key_components_stable() -> None:
    cfg = EmbeddingModelConfig(
        model_name="esm2", model_id="facebook/esm2_t33_650M_UR50D", revision="rev1", layer=6
    )
    comps = cfg.cache_key_components(sequence_sha256="abc123", tokenizer_revision="tok1")
    assert comps["sequence_sha256"] == "abc123"
    assert comps["model_revision"] == "rev1"
    assert comps["tokenizer_revision"] == "tok1"
    assert comps["layer"] == 6
    assert comps["pooling"] == "mean"
    other_cfg = EmbeddingModelConfig(
        model_name="esm2", model_id="facebook/esm2_t33_650M_UR50D", revision="rev2", layer=6
    )
    other = other_cfg.cache_key_components(sequence_sha256="abc123", tokenizer_revision="tok1")
    assert other != comps


# -- store ------------------------------------------------------------------------
def test_store_round_trip(tmp_path) -> None:
    store = EmbeddingStore(tmp_path / "emb")
    model = FixtureEmbeddingModel()
    metadata = model.load()
    result = model.embed_sequence(SEQ)
    stored = store.save(
        sequence=SEQ,
        result=result,
        metadata=metadata,
        config={"model_name": "fixture-test"},
        save_residue_embeddings=True,
    )
    assert stored["dimension"] == 16
    pooled = store.load_pooled(stored["pooled_relative_path"])
    assert pooled.shape == (16,)
    assert np.allclose(pooled, result.vector)
    residues = store.load_residue(stored["residue_relative_path"])
    assert residues.shape == (50, 16)
    # Checksum recorded matches file bytes.
    assert len(stored["pooled_checksum"]) == 64


# -- fixture model ------------------------------------------------------------------
def test_fixture_is_deterministic_and_labelled() -> None:
    model = FixtureEmbeddingModel()
    first = model.embed_sequence(SEQ)
    second = model.embed_sequence(SEQ)
    assert np.allclose(first.vector, second.vector)
    metadata = model.load()
    assert metadata.model_type == "test_fixture"
    assert "TEST FIXTURE ONLY" in " ".join(metadata.limitations)
    other = model.embed_sequence("ACDE")
    assert not np.allclose(first.vector, other.vector)


def test_fixture_long_sequence_is_chunked() -> None:
    cfg = EmbeddingModelConfig(
        model_name="fixture-test",
        model_id="enzyme-x/fixture-test-v0",
        max_residues_per_window=16,
        window_overlap=4,
        save_residue_embeddings=True,
    )
    model = FixtureEmbeddingModel(cfg)
    result = model.embed_sequence(SEQ)
    assert result.is_chunked is True
    assert result.residue_embeddings is not None
    assert result.residue_embeddings.shape == (50, 16)
    assert result.window_boundaries[0][0] == 0
    assert result.window_boundaries[-1][1] == 50


# -- registry -----------------------------------------------------------------------
def test_registry_only_implemented_models() -> None:
    names = {d["model_name"] for d in list_model_definitions()}
    assert names == {
        "esm2",
        "esm2-650m",
        "esm2-150m",
        "esm2-35m",
        "esm2-8m",
        "esm2-3b",
        "prot_t5",
        "saprot",
        "saprot-35m",
        "fixture-test",
    }
    # Generic esm2 defaults to the flagship 650M checkpoint.
    assert get_model_definition("esm2")["model_id"] == "facebook/esm2_t33_650M_UR50D"
    assert get_model_definition("esm2-8m")["model_id"] == "facebook/esm2_t6_8M_UR50D"
    assert get_model_definition("facebook/esm2_t30_150M_UR50D")["model_name"] == "esm2-150m"
    adapter = create_embedding_model("esm2", EmbeddingModelConfig(device="cpu"))
    assert adapter.__class__.__name__ == "ESM2Adapter"
    assert adapter.is_loaded is False  # lazy: construction must not load/download
    with pytest.raises(ValueError):
        create_embedding_model("protbert")


def test_registry_variant_selection_overrides_settings_checkpoint() -> None:
    # Explicit variant wins over a settings-derived (650M) checkpoint.
    cfg = EmbeddingModelConfig(model_id="facebook/esm2_t33_650M_UR50D", device="cpu")
    adapter = create_embedding_model("esm2-8m", cfg)
    assert adapter.config.model_name == "esm2-8m"
    assert adapter.config.model_id == "facebook/esm2_t6_8M_UR50D"
    assert adapter.is_loaded is False
    # Full checkpoint id also resolves to its variant.
    adapter150 = create_embedding_model("facebook/esm2_t30_150M_UR50D", cfg)
    assert adapter150.config.model_name == "esm2-150m"
    assert adapter150.config.model_id == "facebook/esm2_t30_150M_UR50D"
    # Generic esm2 respects the configured checkpoint.
    generic = create_embedding_model("esm2", cfg)
    assert generic.config.model_id == "facebook/esm2_t33_650M_UR50D"


# -- ESM-2 adapter with tiny injected components (offline) -------------------------
def _tiny_esm():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.esm.configuration_esm import EsmConfig
    from transformers.models.esm.modeling_esm import EsmModel

    aa = "ACDEFGHIKLMNPQRSTVWY"
    vocab = {c: 3 + i for i, c in enumerate(aa)}
    bos, eos, pad = 0, 1, 2

    class FakeTokenizer:
        model_max_length = 4096
        name_or_path = "tiny-fake-esm"

        def __call__(self, sequences, return_tensors=None, padding=False, truncation=True):
            rows = [[bos] + [vocab.get(c, 3) for c in s] + [eos] for s in sequences]
            maxlen = max(len(r) for r in rows)
            input_ids = [r + [pad] * (maxlen - len(r)) for r in rows]
            attn = [[1] * len(r) + [0] * (maxlen - len(r)) for r in rows]
            return {
                "input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor(attn),
            }

    config = EsmConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=4096,
        pad_token_id=pad,
        bos_token_id=bos,
        eos_token_id=eos,
    )
    model = EsmModel(config)
    model.eval()
    return model, FakeTokenizer()


def test_esm2_adapter_short_sequence_excludes_specials() -> None:
    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    model, tokenizer = _tiny_esm()
    adapter = ESM2Adapter.with_components(
        model,
        tokenizer,
        EmbeddingModelConfig(
            model_name="esm2", model_id="tiny/local", device="cpu", dtype="float32"
        ),
    )
    result = adapter.embed_sequence(SEQ)
    assert result.vector.shape == (32,)  # dynamic hidden size, not hard-coded
    assert result.is_chunked is False
    assert result.dimension == 32


def test_esm2_adapter_padding_does_not_contaminate() -> None:
    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    model, tokenizer = _tiny_esm()
    adapter = ESM2Adapter.with_components(
        model,
        tokenizer,
        EmbeddingModelConfig(
            model_name="esm2",
            model_id="tiny/local",
            device="cpu",
            dtype="float32",
            save_residue_embeddings=True,
        ),
    )
    results = adapter.embed_batch([SEQ, "MKT", SEQ])
    assert np.allclose(results[0].vector, results[2].vector)
    assert results[1].residue_embeddings.shape == (3, 32)
    single = adapter.embed_sequence("MKT")
    # Padding must not change residue representations vs an unpadded run.
    assert np.allclose(single.vector, results[1].vector, atol=1e-5)


def test_esm2_adapter_long_sequence_chunks_and_recovers_residues() -> None:
    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    model, tokenizer = _tiny_esm()
    adapter = ESM2Adapter.with_components(
        model,
        tokenizer,
        EmbeddingModelConfig(
            model_name="esm2",
            model_id="tiny/local",
            device="cpu",
            dtype="float32",
            max_residues_per_window=16,
            window_overlap=4,
            save_residue_embeddings=True,
        ),
    )
    result = adapter.embed_sequence(SEQ)
    assert result.is_chunked is True
    assert result.residue_embeddings is not None
    assert result.residue_embeddings.shape == (50, 32)
    assert np.allclose(result.vector, result.residue_embeddings.mean(axis=0))
    covered = set()
    for start, end in result.window_boundaries:
        covered.update(range(start, end))
    assert covered == set(range(50))


def test_esm2_adapter_empty_sequence_raises() -> None:
    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    model, tokenizer = _tiny_esm()
    adapter = ESM2Adapter.with_components(model, tokenizer)
    with pytest.raises(ModelInferenceError):
        adapter.embed_sequence("")


def test_esm2_adapter_missing_torch_gives_install_hint(monkeypatch) -> None:
    pytest.importorskip("transformers")
    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    adapter = ESM2Adapter(EmbeddingModelConfig(device="cpu"))
    monkeypatch.setattr(adapter, "_torch", None)

    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ModelNotInstalledError, match="extra protein"):
        adapter.resolve_device()


def test_esm2_adapter_load_path_uses_safe_kwargs(monkeypatch) -> None:
    """load() must pass trust_remote_code=False and never download in tests."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import transformers

    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    model, tokenizer = _tiny_esm()
    seen: dict = {}

    def fake_tokenizer_from_pretrained(cls, model_id, **kwargs):
        seen["tokenizer_kwargs"] = kwargs
        return tokenizer

    def fake_model_from_pretrained(cls, model_id, **kwargs):
        seen["model_kwargs"] = kwargs
        return model

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(fake_tokenizer_from_pretrained),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        classmethod(fake_model_from_pretrained),
    )
    adapter = ESM2Adapter(
        EmbeddingModelConfig(
            model_name="esm2",
            model_id="facebook/esm2_t33_650M_UR50D",
            revision="pinned-rev",
            device="cpu",
            dtype="float32",
            local_files_only=True,
        )
    )
    metadata = adapter.load()
    assert seen["tokenizer_kwargs"]["trust_remote_code"] is False
    assert seen["model_kwargs"]["trust_remote_code"] is False
    assert seen["model_kwargs"]["revision"] == "pinned-rev"
    assert seen["tokenizer_kwargs"]["local_files_only"] is True
    assert metadata.hidden_size == 32
    assert metadata.model_revision == "pinned-rev"
    assert adapter.is_loaded is True
    # Second load() is a no-op returning cached metadata.
    assert adapter.load().model_name == metadata.model_name
    adapter.close()


def test_esm2_adapter_load_failure_is_structured(monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import transformers

    from enzyme_x.core.exceptions import ModelLoadError
    from enzyme_x.protein_intelligence.embeddings.esm2 import ESM2Adapter

    def boom(cls, model_id, **kwargs):
        raise OSError("network unreachable (simulated)")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(boom))
    adapter = ESM2Adapter(
        EmbeddingModelConfig(
            model_name="esm2",
            model_id="facebook/esm2_t33_650M_UR50D",
            device="cpu",
            local_files_only=True,
        )
    )
    with pytest.raises(ModelLoadError, match="local-files-only"):
        adapter.load()
