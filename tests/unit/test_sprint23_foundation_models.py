"""Sprint 2/3 foundation-model tests (all mocked/offline).

No torch, GPU, network or real weights: the Biohub ``esm`` package is
faked at the ``sys.modules`` boundary, subprocess tools are fake
executables, and BioNeMo uses an injected transport. These tests pin
*interfaces, honesty and cache identity* — not scientific accuracy.
"""

from __future__ import annotations

import json
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

from enzyme_x.core.exceptions import EnzymeXError, ModelNotInstalledError

SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP"  # 36 aa


# -- fakes -----------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def to(self, device: str) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def tolist(self) -> list:
        return self._arr.tolist()


class _FakeEsmcTokenizer:
    def __call__(self, sequences, return_tensors="pt", padding=True):
        rows = [[1] + [7] * len(s) + [3] for s in sequences]
        width = max(len(r) for r in rows)
        input_ids = [r + [0] * (width - len(r)) for r in rows]
        attention = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
        return {"input_ids": input_ids, "attention_mask": attention}


class _FakeEsmcModel:
    calls = 0
    last_batch = None

    def __init__(self) -> None:
        self.config = types.SimpleNamespace(_name_or_path="biohub/ESMC-300M")
        self.device = "cpu"

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        cls.calls = 0
        return cls()

    def __call__(self, input_ids=None, attention_mask=None, output_hidden_states=False):
        type(self).calls += 1
        type(self).last_batch = [list(r) for r in input_ids]
        width = len(input_ids[0])
        # Layer L tensor is filled with float(L): pooled value reveals layer.
        states = []
        for layer in range(31):
            arr = np.full((len(input_ids), width, 8), float(layer), dtype=np.float32)
            states.append(_FakeTensor(arr))
        return types.SimpleNamespace(hidden_states=states)


def _install_fake_esm(monkeypatch) -> None:
    esm_pkg = types.ModuleType("esm")
    models_mod = types.ModuleType("esm.models")
    esmc_mod = types.ModuleType("esm.models.esmc")
    esmc_mod.EsmcForMaskedLM = _FakeEsmcModel
    esmc_mod.EsmcTokenizer = _FakeEsmcTokenizer
    esm_pkg.models = models_mod
    monkeypatch.setitem(sys.modules, "esm", esm_pkg)
    monkeypatch.setitem(sys.modules, "esm.models", models_mod)
    monkeypatch.setitem(sys.modules, "esm.models.esmc", esmc_mod)


def _write_executable(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    script.chmod(0o755)
    return script


# -- registry --------------------------------------------------------------------


def test_registry_has_all_sprint23_components() -> None:
    from enzyme_x.model_zoo import list_model_cards

    keys = {c.key for c in list_model_cards()}
    expected = {
        "esmc-300m",
        "esmc-600m",
        "esmc-6b",
        "esm3-open",
        "esm3-sm-open",
        "openfold3",
        "alphafold3",
        "esmfold2",
        "esmfold2-fast",
        "esmfold",
        "boltz2",
        "chai1",
        "bionemo-esm2",
        "bionemo-esm1nv",
        "mmseqs2",
        "foldseek",
        "dssp",
        "freesasa",
        "hmmer",
        "interproscan",
    }
    assert expected <= keys


def test_registry_licences_separate_code_and_weights() -> None:
    from enzyme_x.model_zoo import get_model_card

    af3 = get_model_card("alphafold3")
    assert af3 is not None and "Apache-2.0" in (af3.licence_code or "")
    assert "Terms of Use" in (af3.licence_weights or "")
    assert af3.licence_status == "verified"
    fold2 = get_model_card("esmfold2")
    assert fold2 is not None and fold2.licence_status == "verified"
    assert "MIT" in (fold2.licence_weights or "")
    chai = get_model_card("chai1")
    assert chai is not None and chai.status == "implemented-gated"
    boltz = get_model_card("boltz2")
    assert boltz is not None and boltz.status == "implemented"


def test_probe_is_honest_without_dependencies(monkeypatch) -> None:
    from enzyme_x.model_zoo import probe_model

    monkeypatch.delenv("ENZYME_X_BIONEMO_ENDPOINT", raising=False)
    esmc = probe_model("esmc-300m")
    assert esmc["ready"] is False  # no esm/torch in this environment
    assert esmc["deps_satisfied"] is False
    provider = probe_model("bionemo-esm2")
    assert provider["ready"] is False and provider["configured"] is False
    # AlphaFold 3 must never report ready without an operator checkout/params.
    af3 = probe_model("alphafold3")
    assert af3["ready"] is False and af3["configured"] is False
    # Configuration presence (names only) flips `configured`, never leaks values.
    monkeypatch.setenv("ENZYME_X_BIONEMO_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("NGC_API_KEY", "test-only-value")
    provider2 = probe_model("bionemo-esm2")
    assert provider2["configured"] is True


def test_create_adapter_routing_and_lazy_construction() -> None:
    from enzyme_x.model_zoo import create_adapter
    from enzyme_x.model_zoo.embeddings.esmc import ESMCAdapter
    from enzyme_x.model_zoo.interaction.chai1 import Chai1Adapter
    from enzyme_x.model_zoo.providers.bionemo import BioNeMoProvider
    from enzyme_x.model_zoo.structure.alphafold3 import AlphaFold3Adapter
    from enzyme_x.model_zoo.structure.esmfold2 import ESMFold2Adapter

    assert isinstance(create_adapter("esmc-300m"), ESMCAdapter)
    assert isinstance(create_adapter("esmfold2"), ESMFold2Adapter)
    assert isinstance(create_adapter("esmfold2-fast"), ESMFold2Adapter)
    assert isinstance(create_adapter("chai1"), Chai1Adapter)
    assert isinstance(create_adapter("alphafold3"), AlphaFold3Adapter)
    assert isinstance(create_adapter("bionemo-esm2"), BioNeMoProvider)
    # DB-bound runners refuse with a pointer to the canonical runner.
    with pytest.raises(EnzymeXError, match="predict_structure_openfold3"):
        create_adapter("openfold3")
    with pytest.raises(EnzymeXError, match="predict_interaction"):
        create_adapter("boltz2")
    # Legacy evaluated card still refuses constructively.
    with pytest.raises(EnzymeXError, match="evaluated-not-integrated"):
        create_adapter("esmfold")


# -- ESMC adapter (fake esm package) ----------------------------------------------


def test_esmc_adapter_embeds_with_fake_package(monkeypatch) -> None:
    _install_fake_esm(monkeypatch)
    from enzyme_x.model_zoo.embeddings.esmc import ESMCAdapter
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    adapter = ESMCAdapter(
        "esmc-300m",
        EmbeddingModelConfig(model_name="esmc-300m", model_id="biohub/ESMC-300M", device="cpu"),
    )
    result = adapter.embed_sequence("ACDE")
    assert result.dimension == 8
    assert result.layer_index == 30  # last layer by default
    assert float(result.vector[0]) == pytest.approx(30.0)  # layer-fill value
    metadata = adapter.model_metadata()
    assert metadata.hidden_size == 960
    assert metadata.model_revision == "biohub/ESMC-300M"


def test_esmc_adapter_layer_selection(monkeypatch) -> None:
    _install_fake_esm(monkeypatch)
    from enzyme_x.model_zoo.embeddings.esmc import ESMCAdapter
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    adapter = ESMCAdapter(
        "esmc-300m",
        EmbeddingModelConfig(
            model_name="esmc-300m", model_id="biohub/ESMC-300M", device="cpu", layer=2
        ),
    )
    result = adapter.embed_sequence("ACDE")
    assert result.layer_index == 2
    assert float(result.vector[0]) == pytest.approx(2.0)


def test_esmc_adapter_windowing_never_truncates(monkeypatch) -> None:
    _install_fake_esm(monkeypatch)
    from enzyme_x.model_zoo.embeddings.esmc import ESMCAdapter
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    adapter = ESMCAdapter(
        "esmc-300m",
        EmbeddingModelConfig(
            model_name="esmc-300m",
            model_id="biohub/ESMC-300M",
            device="cpu",
            max_residues_per_window=16,
            window_overlap=4,
            save_residue_embeddings=True,
        ),
    )
    sequence = "A" * 40
    result = adapter.embed_sequence(sequence)
    assert result.is_chunked is True
    assert result.window_boundaries[0] == (0, 16)
    assert result.window_boundaries[-1][1] == 40
    assert result.residue_embeddings is not None
    assert result.residue_embeddings.shape == (40, 8)


def test_esmc_adapter_batch_is_one_padded_call(monkeypatch) -> None:
    _install_fake_esm(monkeypatch)
    from enzyme_x.model_zoo.embeddings.esmc import ESMCAdapter
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

    adapter = ESMCAdapter(
        "esmc-300m",
        EmbeddingModelConfig(model_name="esmc-300m", model_id="biohub/ESMC-300M", device="cpu"),
    )
    results = adapter.embed_batch(["ACDE", "ACDEFGHIK"])
    assert len(results) == 2
    assert _FakeEsmcModel.calls == 1  # single padded forward for the bucket
    assert all(r.dimension == 8 for r in results)


# -- batch engine ------------------------------------------------------------------


class _CountingAdapter:
    def __init__(self, fail_seqs: set[str] | None = None, fail_batch_with: str | None = None):
        self.batch_calls = 0
        self.fail_seqs = fail_seqs or set()
        self.fail_batch_with = fail_batch_with

    def embed_batch(self, sequences):
        self.batch_calls += 1
        if self.fail_batch_with is not None and self.fail_batch_with in sequences:
            raise RuntimeError("batch boom")
        out = []
        for seq in sequences:
            if seq in self.fail_seqs:
                raise RuntimeError(f"bad {seq}")
            out.append(_result(seq))
        return out

    def embed_sequence(self, sequence):
        if sequence in self.fail_seqs:
            raise RuntimeError(f"bad {sequence}")
        return _result(sequence)


def _result(seq: str):
    from enzyme_x.protein_intelligence.embeddings.base import EmbeddingResult

    return EmbeddingResult(vector=np.full((4,), float(len(seq))), dimension=4)


def test_batch_engine_buckets_and_isolates_failures() -> None:
    from enzyme_x.protein_intelligence.embeddings.batch import (
        EmbeddingBatchItem,
        run_embedding_batches,
    )

    items = [
        EmbeddingBatchItem(key=f"p{i}", sequence=s, index=i)
        for i, s in enumerate(["AAAA", "AAAAAAAA", "BAD", "AA"])
    ]
    adapter = _CountingAdapter(fail_seqs={"BAD"})
    outcomes, plan = run_embedding_batches(adapter, items, batch_size=2)
    assert [o.key for o in outcomes] == ["p0", "p1", "p2", "p3"]  # input order
    assert outcomes[2].error is not None and outcomes[2].result is None
    assert all(o.error is None for i, o in enumerate(outcomes) if i != 2)
    assert plan.as_dict()["batch_count"] >= 2


def test_batch_engine_falls_back_when_bucket_fails() -> None:
    from enzyme_x.protein_intelligence.embeddings.batch import (
        EmbeddingBatchItem,
        run_embedding_batches,
    )

    items = [
        EmbeddingBatchItem(key=f"p{i}", sequence=s, index=i)
        for i, s in enumerate(["AAAA", "CCCC", "GG"])
    ]
    adapter = _CountingAdapter(fail_batch_with="CCCC")
    outcomes, _plan = run_embedding_batches(adapter, items, batch_size=3)
    assert all(o.result is not None for o in outcomes)
    assert outcomes[0].batched is False  # fell back to per-item


# -- cache identity + atomic writes --------------------------------------------------


def test_cache_keys_bind_every_identity_component(tmp_path) -> None:
    from enzyme_x.model_zoo.storage.cache import (
        atomic_write_bytes,
        embedding_cache_key,
        structure_cache_key,
    )

    base = {
        "sequence_digest": "ab" * 32,
        "model_id": "biohub/ESMC-300M",
        "model_revision": "rev1",
        "tokenizer_revision": "tok1",
        "layer_index": 30,
        "pooling": "mean",
        "window_max_residues": 2046,
        "window_overlap": 128,
        "precision": "bfloat16",
    }
    k1 = embedding_cache_key(**base)
    assert k1 == embedding_cache_key(**base)
    assert k1 != embedding_cache_key(**{**base, "layer_index": 29})
    assert k1 != embedding_cache_key(**{**base, "precision": "float32"})
    assert k1 != embedding_cache_key(**{**base, "model_revision": "rev2"})
    s1 = structure_cache_key(
        sequence_digest="ab" * 32,
        model_id="esmfold2-fast",
        model_revision=None,
        settings={"steps": 100},
        seeds=(1,),
    )
    s2 = structure_cache_key(
        sequence_digest="ab" * 32,
        model_id="esmfold2-fast",
        model_revision=None,
        settings={"steps": 100},
        seeds=(2,),
    )
    assert s1 != s2

    target = tmp_path / "artifact.bin"
    atomic_write_bytes(target, b"one")
    assert atomic_write_bytes(target, b"one")  # idempotent same content
    with pytest.raises(FileExistsError):
        atomic_write_bytes(target, b"two")  # never silently overwrite
    atomic_write_bytes(target, b"two", overwrite=True)
    assert target.read_bytes() == b"two"


# -- BioNeMo provider ------------------------------------------------------------------


def test_bionemo_provider_env_auth_and_parsing(monkeypatch) -> None:
    from enzyme_x.model_zoo.providers.bionemo import BioNeMoProvider

    seen: dict = {}

    def transport(method, url, headers, payload, timeout):
        seen.update(method=method, url=url, headers=headers, payload=payload)
        return 200, {"embedding": [0.1, 0.2, 0.3]}

    monkeypatch.setenv("NGC_API_KEY", "secret-test-value")
    provider = BioNeMoProvider(
        "bionemo-esm2", base_url="http://nim.local:8000/", transport=transport
    )
    assert provider.base_url == "http://nim.local:8000"
    result = provider.embed_sequence("ACDE")
    assert result.dimension == 3
    assert seen["headers"]["Authorization"] == "Bearer secret-test-value"
    assert seen["url"].endswith("/esm2/embeddings")
    assert seen["payload"] == {"sequence": "ACDE"}
    # Key never appears in metadata/provenance strings.
    assert "secret-test-value" not in json.dumps(provider.model_metadata().model_dump(mode="json"))


def test_bionemo_provider_missing_config_is_honest(monkeypatch) -> None:
    from enzyme_x.model_zoo.providers.bionemo import BioNeMoProvider

    monkeypatch.delenv("NGC_API_KEY", raising=False)
    provider = BioNeMoProvider("bionemo-esm2", transport=lambda *a: (200, {}))
    with pytest.raises(ModelNotInstalledError, match="ENZYME_X_BIONEMO_ENDPOINT"):
        provider.load()
    provider2 = BioNeMoProvider(
        "bionemo-esm2", base_url="http://nim.local", transport=lambda *a: (200, {})
    )
    with pytest.raises(ModelNotInstalledError, match="NGC_API_KEY"):
        provider2.load()
    with pytest.raises(Exception, match="credentials"):
        BioNeMoProvider(
            "bionemo-esm2",
            base_url="http://user:pass@nim.local",
            transport=lambda *a: (200, {}),
        )


def test_bionemo_provider_http_error_surfaces(monkeypatch) -> None:
    from enzyme_x.core.exceptions import ModelInferenceError
    from enzyme_x.model_zoo.providers.bionemo import BioNeMoProvider

    monkeypatch.setenv("NGC_API_KEY", "k")
    provider = BioNeMoProvider(
        "bionemo-esm2",
        base_url="http://nim.local",
        transport=lambda *a: (503, {"detail": "warming up"}),
    )
    with pytest.raises(ModelInferenceError, match="503"):
        provider.embed_sequence("ACDE")


# -- ESM3 adapter ------------------------------------------------------------------------


def _install_fake_esm3(monkeypatch) -> None:
    esm_pkg = types.ModuleType("esm")
    models_mod = types.ModuleType("esm.models")
    esm3_mod = types.ModuleType("esm.models.esm3")
    sdk_mod = types.ModuleType("esm.sdk.api")

    class _ESMProtein:
        def __init__(self, sequence=None, **kw):
            self.sequence = sequence

    class _SamplingConfig:
        def __init__(self, return_per_residue_embeddings=False):
            self.return_per_residue_embeddings = return_per_residue_embeddings

    class _GenerationConfig:
        def __init__(self, track=None, num_steps=None):
            self.track = track
            self.num_steps = num_steps

    class _ESM3:
        @classmethod
        def from_pretrained(cls, name, **kw):
            return cls()

        def to(self, device):
            return self

        def encode(self, protein):
            return types.SimpleNamespace(seq=protein.sequence)

        def forward_and_sample(self, tensor, config):
            n = len(tensor.seq)
            return types.SimpleNamespace(
                per_residue_embedding=_FakeTensor(np.ones((n, 6), dtype=np.float32))
            )

        def generate(self, protein, config):
            return types.SimpleNamespace(sequence=protein.sequence.replace("_", "A"))

    esm3_mod.ESM3 = _ESM3
    sdk_mod.ESMProtein = _ESMProtein
    sdk_mod.SamplingConfig = _SamplingConfig
    sdk_mod.GenerationConfig = _GenerationConfig
    monkeypatch.setitem(sys.modules, "esm", esm_pkg)
    monkeypatch.setitem(sys.modules, "esm.models", models_mod)
    monkeypatch.setitem(sys.modules, "esm.models.esm3", esm3_mod)
    sdk_pkg = types.ModuleType("esm.sdk")
    sdk_pkg.__path__ = []  # type: ignore[attr-defined]
    sdk_pkg.api = sdk_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "esm.sdk", sdk_pkg)
    monkeypatch.setitem(sys.modules, "esm.sdk.api", sdk_mod)


def test_esm3_open_adapter_embed_and_generate(monkeypatch) -> None:
    _install_fake_esm3(monkeypatch)
    from enzyme_x.model_zoo.design.esm3 import ESM3Adapter

    adapter = ESM3Adapter()
    result = adapter.embed_sequence("ACDE")
    assert result.dimension == 6
    generated = adapter.generate("AC_LA", num_steps=4)
    assert "_" not in generated.sequence
    assert generated.evidence_class == "generated_hypothesis"
    assert generated.config["masked_positions"] == 1


def test_esm3_missing_package_fails_loudly(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "esm", None)
    from enzyme_x.model_zoo.design.esm3 import ESM3Adapter

    with pytest.raises(ModelNotInstalledError, match="ESM3 unavailable"):
        ESM3Adapter().load()


# -- ESMFold2 adapter ----------------------------------------------------------------------


def _install_fake_esmfold2(monkeypatch) -> None:
    esm_pkg = types.ModuleType("esm")
    models_pkg = types.ModuleType("esm.models")
    fold_mod = types.ModuleType("esm.models.esmfold2")

    class _ProteinInput:
        def __init__(self, id=None, sequence=None, **kw):
            self.id, self.sequence = id, sequence

    class _SPI:
        def __init__(self, sequences=None):
            self.sequences = sequences

    class _Complex:
        def to_mmcif(self):
            return "data_fake\n#\n"

    class _Builder:
        def fold(self, model, spi, **kw):
            assert any(isinstance(s, _ProteinInput) for s in spi.sequences)
            return types.SimpleNamespace(
                complex=_Complex(),
                plddt=_FakeTensor(np.array([90.0, 80.0], dtype=np.float32)),
                ptm=0.87,
                iptm=0.66,
            )

    class _Model:
        @classmethod
        def from_pretrained(cls, name, **kw):
            return cls()

        def eval(self):
            return self

        def to(self, device):
            return self

    fold_mod.ProteinInput = _ProteinInput
    fold_mod.StructurePredictionInput = _SPI
    fold_mod.ESMFold2InputBuilder = _Builder
    fold_mod.EsmFold2Model = _Model
    monkeypatch.setitem(sys.modules, "esm", esm_pkg)
    monkeypatch.setitem(sys.modules, "esm.models", models_pkg)
    monkeypatch.setitem(sys.modules, "esm.models.esmfold2", fold_mod)


def test_esmfold2_adapter_predict(monkeypatch) -> None:
    _install_fake_esmfold2(monkeypatch)
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest
    from enzyme_x.model_zoo.structure.esmfold2 import ESMFold2Adapter

    adapter = ESMFold2Adapter("esmfold2-fast", device="cpu")
    result = adapter.predict(
        StructurePredictionRequest(
            sequences=[{"id": "A", "kind": "protein", "sequence": "ACDE"}],
            seeds=(7,),
        )
    )
    assert result.format == "mmcif"
    assert result.ptm == pytest.approx(0.87)
    assert result.plddt == [90.0, 80.0]
    assert result.confidence["plddt_kind"] == "plddt"


def test_esmfold2_fast_rejects_msa(monkeypatch) -> None:
    _install_fake_esmfold2(monkeypatch)
    from enzyme_x.core.exceptions import DataValidationError
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest
    from enzyme_x.model_zoo.structure.esmfold2 import ESMFold2Adapter

    adapter = ESMFold2Adapter("esmfold2-fast", device="cpu")
    with pytest.raises(DataValidationError, match="single-sequence"):
        adapter.predict(
            StructurePredictionRequest(
                sequences=[{"id": "A", "kind": "protein", "sequence": "ACDE"}],
                msa_path="/tmp/x.a3m",
            )
        )


# -- AlphaFold3 adapter ---------------------------------------------------------------------


def test_af3_input_and_missing_checkout() -> None:
    from enzyme_x.model_zoo.structure.alphafold3 import AlphaFold3Adapter, build_af3_input
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest

    payload = build_af3_input(
        StructurePredictionRequest(
            sequences=[{"id": "A", "kind": "protein", "sequence": "ACDE"}],
            seeds=(3, 4),
        ),
        name="test",
    )
    assert payload["modelSeeds"] == [3, 4]
    assert payload["sequences"][0]["protein"]["sequence"] == "ACDE"
    with pytest.raises(ModelNotInstalledError, match="Model Parameters Terms of Use"):
        AlphaFold3Adapter(checkout_path="/nonexistent/af3", model_dir="/also/missing").load()


FAKE_AF3_RUNNER = """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
def grab(prefix):
    for a in args:
        if a.startswith(prefix):
            return Path(a.split("=", 1)[1])
    return None

out = grab("--output_dir=")
out.mkdir(parents=True, exist_ok=True)
(out / "test_model.cif").write_text("data_fake\\n#\\n")
(out / "test_ranking_scores.csv").write_text(
    "seed,model,ranking_score,iptm,ptm,fraction_disordered,has_clash\\n"
    "3,0,0.91,0.82,0.88,0.01,0\\n"
)
(out / "test_summary_confidences.json").write_text(json.dumps({"ranking_score": 0.91}))
"""


def test_af3_adapter_with_fake_checkout(tmp_path) -> None:
    checkout = tmp_path / "alphafold3"
    checkout.mkdir()
    (checkout / "run_alphafold.py").write_text(FAKE_AF3_RUNNER, encoding="utf-8")
    model_dir = tmp_path / "params"
    model_dir.mkdir()
    from enzyme_x.model_zoo.structure.alphafold3 import AlphaFold3Adapter
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest

    adapter = AlphaFold3Adapter(
        checkout_path=checkout,
        model_dir=model_dir,
        python_executable=sys.executable,
        timeout_seconds=60,
    )
    result = adapter.predict(
        StructurePredictionRequest(sequences=[{"id": "A", "kind": "protein", "sequence": "ACDE"}]),
        work_dir=tmp_path / "work",
        name="test",
    )
    assert result.confidence["ptm"] == pytest.approx(0.88)
    assert result.confidence["ranking_score"] == pytest.approx(0.91)


# -- Chai-1 adapter ---------------------------------------------------------------------------


FAKE_CHAI = """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
out = Path(args[2])
out.mkdir(parents=True, exist_ok=True)
(out / "pred.model_idx_0.cif").write_text("data_fake\\\\n#\\\\n")
(out / "aggregates_scores.json").write_text(json.dumps({"aggregate_score": 0.77}))
"""


def test_chai_adapter_with_fake_cli(tmp_path) -> None:
    fake = _write_executable(tmp_path, "chai-lab", FAKE_CHAI)
    from enzyme_x.model_zoo.interaction.chai1 import Chai1Adapter
    from enzyme_x.model_zoo.structure.base import StructurePredictionRequest

    adapter = Chai1Adapter(executable=str(fake), timeout_seconds=30)
    result = adapter.predict(
        StructurePredictionRequest(
            sequences=[
                {"id": "A", "kind": "protein", "sequence": "ACDE"},
                {"id": "L", "kind": "ligand", "smiles": "CCO"},
            ]
        ),
        work_dir=tmp_path / "work",
    )
    assert result.model_key == "chai1"
    assert result.confidence["scores"]["aggregate_score"] == pytest.approx(0.77)


def test_chai_missing_cli_is_honest(monkeypatch) -> None:
    from enzyme_x.model_zoo.interaction.chai1 import Chai1Adapter

    monkeypatch.setattr("enzyme_x.model_zoo.interaction.chai1.shutil.which", lambda _: None)
    monkeypatch.setattr(
        "enzyme_x.model_zoo.interaction.chai1.importlib.util.find_spec", lambda _: None
    )
    with pytest.raises(ModelNotInstalledError, match="Chai-1 unavailable"):
        Chai1Adapter().load()


# -- external tools: parsers + fake binaries ----------------------------------------------------


def test_tool_parsers() -> None:
    from enzyme_x.protein_intelligence.structures.tools import (
        parse_dssp_text,
        parse_foldseek_m8,
        parse_freesasa_json,
        parse_hmmscan_tblout,
        parse_interproscan_tsv,
    )

    m8 = "q1\tt1\t0.95\t120\t3\t0\t1\t120\t1\t120\t1e-30\t250.5\t0.99\n"
    hits = parse_foldseek_m8(_tmp_file(m8))
    assert hits[0]["fident"] == pytest.approx(0.95) and hits[0]["prob"] == pytest.approx(0.99)

    dssp_text = (
        "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC\n"
        "    1    1 A    H                 10\n"
        "    2    2 A    E                  9\n"
        "    3    3 A    -                  8\n"
    )
    parsed = parse_dssp_text(dssp_text)
    assert parsed["residue_count"] == 3
    assert parsed["helix_fraction"] == pytest.approx(1 / 3)

    sasa = parse_freesasa_json(
        {
            "chains": {
                "A": {
                    "residues": [
                        {
                            "residue_number": 1,
                            "residue_name": "ALA",
                            "area": 100.0,
                            "rel_area": 0.5,
                        },
                        {
                            "residue_number": 2,
                            "residue_name": "MET",
                            "area": 200.0,
                            "rel_area": 1.0,
                        },
                    ]
                }
            }
        }
    )
    assert sasa["total_area"] == pytest.approx(300.0)
    assert sasa["mean_rel_area"] == pytest.approx(0.75)

    tbl = (
        "# Program: hmmscan\n"
        "PfamA\tPF00001\tquery\t-\t1e-25\t90.1\t0.2\t1\t50\t2\t51\t2\t51\t0.97\tsome description\n"
    )
    hhits = parse_hmmscan_tblout(_tmp_file(tbl))
    assert hhits[0]["target_accession"] == "PF00001"
    assert hhits[0]["evalue"] == pytest.approx(1e-25)

    tsv = "P1\tabc\t100\tPfam\tPF1\tdesc\t1\t50\t25.0\tT\t2024-01-01\tIPR1\tinter\tGO:1\t-\n"
    rows = parse_interproscan_tsv(_tmp_file(tsv))
    assert rows[0]["interpro_accession"] == "IPR1"
    assert rows[0]["start"] == 1


def _tmp_file(text: str) -> Path:
    import tempfile

    handle = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    handle.write(text)
    handle.close()
    return Path(handle.name)


def test_dssp_and_freesasa_fake_binaries(tmp_path, settings) -> None:
    from enzyme_x.protein_intelligence.structures.tools import run_dssp, run_freesasa

    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n", encoding="utf-8")
    fake_dssp = _write_executable(
        tmp_path,
        "mkdssp",
        """
import sys
sys.stdout.write(
    "  #  RESIDUE AA STRUCTURE BP1 BP2  ACC\\n"
    "    1    1 A    H                 10\\n"
    "    2    2 A    -                  9\\n"
)
""",
    )
    result = run_dssp(structure, settings=settings, executable=str(fake_dssp))
    assert result["residue_count"] == 2

    fake_sasa = _write_executable(
        tmp_path,
        "freesasa",
        """
import json
print(json.dumps({"chains": {"A": {"residues": [
    {"residue_number": 1, "area": 50.0, "rel_area": 0.25}]}}}))
""",
    )
    sasa = run_freesasa(structure, settings=settings, executable=str(fake_sasa))
    assert sasa["total_area"] == pytest.approx(50.0)


def test_tool_missing_binary_is_honest(tmp_path, settings) -> None:
    from enzyme_x.protein_intelligence.structures.tools import locate_tool

    with pytest.raises(ModelNotInstalledError, match="foldseek executable not found"):
        locate_tool("foldseek", configured="/definitely/missing/foldseek", names=())


# -- multimodal fusion ----------------------------------------------------------------------------


def test_multimodal_groups_preserved_and_fusion_explicit() -> None:
    from enzyme_x.protein_intelligence.consolidation.multimodal import (
        assemble_multimodal_profile,
        fuse_groups,
    )

    profile = assemble_multimodal_profile(
        protein={"id": "p1"},
        embeddings_by_model={"esm2-650m": [{"dimension": 1280}], "esmc-300m": [{"dimension": 960}]},
        sequence_sha256="ab" * 32,
    )
    groups = profile["groups"]
    assert set(groups["embeddings"]) == {"esm2-650m", "esmc-300m"}  # never merged
    assert profile["fusion_manifest"]["groups"]["embeddings"]["count"] == 2
    assert groups["experimental_annotations"] == []

    a = np.ones((3, 2))
    b = np.ones((3, 5)) * 2
    separate = fuse_groups({"a": a, "b": b})
    assert separate["matrix"] is None
    assert separate["manifest"]["b"] == {"shape": [3, 5], "columns": [0, 5]}
    concat = fuse_groups({"a": a, "b": b}, strategy="concat_with_manifest")
    assert concat["matrix"].shape == (3, 7)
    assert concat["manifest"] == {"a": [0, 2], "b": [2, 7]}
    with pytest.raises(ValueError, match="row counts"):
        fuse_groups({"a": a, "b": np.ones((4, 1))})
    with pytest.raises(ValueError, match="unknown fusion strategy"):
        fuse_groups({"a": a}, strategy="stack_everything")


# -- Phase J ablation harness (pure functions + honest empty-DB run) ----------------------


def test_ablation_evaluate_groups_identical_splits() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "multimodal_ablation", Path(__file__).parents[2] / "scripts" / "multimodal_ablation.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]

    rng = np.random.default_rng(7)
    y = rng.normal(size=30)
    clusters = np.array([f"c{i % 6}" for i in range(30)])
    out = mod.evaluate_groups(
        {"conds": rng.normal(size=(30, 3)), "emb": rng.normal(size=(30, 5))}, y, clusters
    )
    assert out["status"] == "evaluated"
    assert out["splits"].startswith("sequence_cluster_groupkfold3")
    assert out["fusion_manifest"] == {"conds": [0, 3], "emb": [3, 8]}
    assert out["models"]["__fused__"]["ridge"]["metrics"]["mae"] is not None

    small = mod.evaluate_groups({"a": np.ones((4, 2))}, np.ones(4), np.array(["x", "y", "x", "y"]))
    assert small["status"] == "insufficient_for_grouped_evaluation"


def test_ablation_script_empty_db_is_honest(tmp_path, settings) -> None:
    import subprocess

    report_path = tmp_path / "ablation.json"
    env = {
        **__import__("os").environ,
        "ENZYME_X_DATA_DIR": str(settings.data_dir),
        "ENZYME_X_DATABASE_URL": str(settings.database_url),
        "ENZYME_X_ENVIRONMENT": "test",
        "PYTHONPATH": "src",
    }
    completed = subprocess.run(
        [sys.executable, "scripts/multimodal_ablation.py", "--out", str(report_path)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        cwd=str(Path(__file__).parents[2]),
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for target_key, entry in report["targets"].items():
        # Empty corpus: every target must report its blocker, never a score.
        assert entry["status"] in {"not_eligible", "insufficient_for_grouped_evaluation"}, (
            target_key,
            entry,
        )
