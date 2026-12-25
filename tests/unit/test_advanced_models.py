"""Advanced protein models: ProtT5 + SaProt backends, OpenFold3 + Boltz-2
runners. All offline — numpy fakes for adapters, fake executables for the
subprocess runners. No torch, GPU, network, or real weights required.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from enzyme_x.core.exceptions import (
    DataValidationError,
    ModelInferenceError,
    ModelNotInstalledError,
)
from enzyme_x.database.models import Protein
from enzyme_x.database.protein_models import ModelExecution, ProteinStructure
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

SEQ = "ACDEFGHIKLMNPQRSTVWY" * 3  # 60 residues
TOKENS = "qqqq" * 15  # 60 structure tokens aligned 1:1


# -- numpy fakes (no torch needed) -----------------------------------------------


class _FakeT5Model:
    class config:  # noqa: N801 - mimics HF config surface
        d_model = 16
        num_layers = 2

    def __call__(self, input_ids=None, attention_mask=None, output_hidden_states=False):
        length = len(input_ids[0]) if input_ids else 0
        return type("O", (), {"last_hidden_state": np.ones((1, length, 16), np.float32)})()


class _FakeT5Tokenizer:
    def __call__(self, texts, add_special_tokens=True, padding="longest"):
        rows = [[7] * (len(t.split()) + 1) for t in texts]  # residues + EOS
        return {"input_ids": rows, "attention_mask": [[1] * len(r) for r in rows]}


class _FakeSaprotModel:
    class config:  # noqa: N801
        hidden_size = 8
        num_hidden_layers = 3

    def __call__(self, input_ids=None, attention_mask=None, output_hidden_states=False):
        length = len(input_ids[0]) if input_ids else 0
        return type("O", (), {"last_hidden_state": np.ones((1, length, 8), np.float32)})()


class _FakeSaprotTokenizer:
    def __call__(self, texts, add_special_tokens=True, padding="longest"):
        rows = []
        for text in texts:
            seq, _, toks = text.partition("#")
            rows.append([0] + [1] * len(seq) + [2] + [3] * len(toks))  # BOS..EOS..3Di
        return {"input_ids": rows, "attention_mask": [[1] * len(r) for r in rows]}


def _prott5_adapter(**overrides):
    from enzyme_x.protein_intelligence.embeddings.prott5 import ProtT5Adapter

    config = EmbeddingModelConfig(
        model_name="prot_t5",
        model_id="Rostlab/prot_t5_xl_uniref50",
        device="cpu",
        **overrides,
    )
    return ProtT5Adapter.with_components(_FakeT5Model(), _FakeT5Tokenizer(), config)


def _saprot_adapter(tokens: dict[str, str] | None = None, **overrides):
    from enzyme_x.protein_intelligence.embeddings.saprot import SaProtAdapter

    config = EmbeddingModelConfig(
        model_name="saprot",
        model_id="westlake-repl/SaProt-650M-AF2",
        device="cpu",
        structure_tokens=tokens,
        **overrides,
    )
    return SaProtAdapter.with_components(_FakeSaprotModel(), _FakeSaprotTokenizer(), config)


def _insert_protein(db, accession: str = "P70001", sequence: str = SEQ) -> Protein:
    protein = Protein(
        name=f"Advanced {accession}",
        uniprot_accession=accession,
        sequence=sequence,
        sequence_length=len(sequence),
        source="synthetic_test",
        source_id=f"adv-{accession}",
    )
    db.add(protein)
    db.commit()
    return protein


# -- registry ----------------------------------------------------------------------


def test_registry_exposes_new_backends() -> None:
    from enzyme_x.protein_intelligence.embeddings.prott5 import ProtT5Adapter
    from enzyme_x.protein_intelligence.embeddings.registry import (
        create_embedding_model,
        list_model_definitions,
    )
    from enzyme_x.protein_intelligence.embeddings.saprot import SaProtAdapter

    names = {d["model_name"] for d in list_model_definitions()}
    assert {"prot_t5", "saprot", "saprot-35m"} <= names

    prott5 = create_embedding_model("prot_t5", EmbeddingModelConfig())
    assert isinstance(prott5, ProtT5Adapter)
    assert prott5.config.model_id == "Rostlab/prot_t5_xl_uniref50"

    saprot = create_embedding_model("saprot", EmbeddingModelConfig(model_id="custom/fork"))
    assert isinstance(saprot, SaProtAdapter)
    assert saprot.config.model_id == "custom/fork"  # explicit override respected


def test_cli_models_lists_new_backends() -> None:
    from enzyme_x.cli.main import app

    result = CliRunner().invoke(app, ["embeddings", "models"])
    assert result.exit_code == 0, result.output
    assert "prot_t5" in result.output
    assert "saprot" in result.output


# -- ProtT5 adapter ------------------------------------------------------------------


def test_prott5_embed_and_residue_shape() -> None:
    adapter = _prott5_adapter(save_residue_embeddings=True)
    result = adapter.embed_sequence(SEQ)
    assert result.vector.shape == (16,)
    assert result.residue_embeddings is not None
    assert result.residue_embeddings.shape == (60, 16)
    assert result.is_chunked is False
    metadata = adapter.model_metadata()
    assert metadata.hidden_size == 16
    assert metadata.licence


def test_prott5_windowing_recovers_full_length() -> None:
    adapter = _prott5_adapter(
        save_residue_embeddings=True, max_residues_per_window=16, window_overlap=4
    )
    result = adapter.embed_sequence(SEQ)
    assert result.is_chunked is True
    assert result.residue_embeddings is not None
    assert result.residue_embeddings.shape == (60, 16)
    covered = set()
    for start, end in result.window_boundaries:
        covered.update(range(start, end))
    assert covered == set(range(60))


def test_prott5_empty_sequence_raises() -> None:
    with pytest.raises(ModelInferenceError):
        _prott5_adapter().embed_sequence("")


def test_prott5_missing_torch_gives_install_hint(monkeypatch) -> None:
    from enzyme_x.protein_intelligence.embeddings.prott5 import ProtT5Adapter

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ModelNotInstalledError, match="protein extra"):
        ProtT5Adapter(EmbeddingModelConfig(model_name="prot_t5")).load()


# -- SaProt adapter --------------------------------------------------------------------


def test_saprot_embed_with_tokens() -> None:
    adapter = _saprot_adapter(tokens={SEQ: TOKENS}, save_residue_embeddings=True)
    result = adapter.embed_sequence(SEQ)
    assert result.vector.shape == (8,)
    assert result.residue_embeddings is not None
    assert result.residue_embeddings.shape == (60, 8)


def test_saprot_refuses_sequence_only() -> None:
    adapter = _saprot_adapter(tokens=None)
    with pytest.raises(ModelInferenceError, match="refusing a sequence-only fallback"):
        adapter.embed_sequence(SEQ)


def test_saprot_token_length_mismatch_raises() -> None:
    adapter = _saprot_adapter(tokens={SEQ: "qqqq"})
    with pytest.raises(ModelInferenceError, match="1:1"):
        adapter.embed_sequence(SEQ)


def test_load_tokens_file(tmp_path) -> None:
    from enzyme_x.protein_intelligence.embeddings.saprot import load_tokens_file

    path = tmp_path / "tokens.tsv"
    path.write_text(
        "accession\ttokens\nP12345\tqqqq\n# comment\n\nP99999\ttttt\n", encoding="utf-8"
    )
    assert load_tokens_file(path) == {"P12345": "qqqq", "P99999": "tttt"}


def test_saprot_service_cache_separates_token_versions(db, settings) -> None:
    """Different 3Di tokens for the same sequence => different cache entry."""
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    protein = _insert_protein(db, accession="P70002")
    service = ProteinIntelligenceService(db, settings=settings)
    adapter = _saprot_adapter(tokens={SEQ: TOKENS})

    def config_for(token_string: str) -> EmbeddingModelConfig:
        return EmbeddingModelConfig(
            model_name="saprot",
            model_id="westlake-repl/SaProt-650M-AF2",
            device="cpu",
            structure_tokens_by_accession={"P70002": token_string},
        )

    first = service.generate_embedding(protein.id, model=adapter, config=config_for(TOKENS))
    assert first["created"] is True
    reused = service.generate_embedding(protein.id, model=adapter, config=config_for(TOKENS))
    assert reused["reused"] is True
    assert reused["embedding_id"] == first["embedding_id"]

    other_tokens = "tttt" * 15
    adapter.config = adapter.config.model_copy(update={"structure_tokens": {SEQ: other_tokens}})
    changed = service.generate_embedding(protein.id, model=adapter, config=config_for(other_tokens))
    assert changed["created"] is True
    assert changed["embedding_id"] != first["embedding_id"]


def test_saprot_missing_tokens_fails_before_load(db, settings) -> None:
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    protein = _insert_protein(db, accession="P70003")
    service = ProteinIntelligenceService(db, settings=settings)
    config = EmbeddingModelConfig(model_name="saprot", model_id="westlake-repl/SaProt-650M-AF2")
    with pytest.raises(DataValidationError, match="SaProt embedding requires"):
        service.generate_embedding(protein.id, config=config)


# -- fake executables for the subprocess runners ---------------------------------------


def _write_executable(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    script.chmod(0o755)
    return script


FAKE_OPENFOLD3 = """
import sys
from pathlib import Path

out = None
for arg in sys.argv[1:]:
    if arg.startswith("--output_dir="):
        out = Path(arg.split("=", 1)[1])
assert out is not None
out.mkdir(parents=True, exist_ok=True)
(out / "enzyme_x_P70001_model.cif").write_text("data_fake\\n#\\n")
"""

FAKE_BOLTZ = """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
out = Path(args[args.index("--out_dir") + 1])
result_dir = out / "boltz_results_input"
result_dir.mkdir(parents=True, exist_ok=True)
(result_dir / "input_model_0.cif").write_text("data_fake\\n#\\n")
(result_dir / "input_confidence_0.json").write_text(json.dumps(
    {"confidence_score": 0.91, "ptm": 0.82, "iptm": 0.77}))
(result_dir / "input_affinity_0.json").write_text(json.dumps(
    {"affinity_pred_value": -1.23, "affinity_probability_binary": 0.87}))
"""

SLEEPING = """
import time
time.sleep(30)
"""


# -- OpenFold3 runner --------------------------------------------------------------------


def test_openfold3_missing_binary_is_honest(db, settings, monkeypatch) -> None:
    import enzyme_x.protein_intelligence.structure_prediction as sp

    protein = _insert_protein(db, accession="P70011")
    monkeypatch.setattr(sp.shutil, "which", lambda _: None)
    with pytest.raises(ModelNotInstalledError, match="OpenFold3 executable not found"):
        sp.predict_structure_openfold3(db, settings, protein.id)


def test_openfold3_fake_binary_registers_structure(db, settings, tmp_path) -> None:
    import enzyme_x.protein_intelligence.structure_prediction as sp

    protein = _insert_protein(db, accession="P70012")
    fake = _write_executable(tmp_path, "run_openfold", FAKE_OPENFOLD3)
    result = sp.predict_structure_openfold3(db, settings, protein.id, executable=str(fake))

    assert result["source"] == "openfold3"
    assert result["classification"] == "predicted"
    row = db.query(ProteinStructure).filter_by(source="openfold3").one()
    assert row.protein_id == protein.id
    assert (settings.structures_dir / row.coordinate_path).exists()
    execution = db.query(ModelExecution).filter_by(model_name="openfold3").one()
    assert execution.status == "completed"


def test_openfold3_timeout_records_failure(db, settings, tmp_path) -> None:
    import enzyme_x.protein_intelligence.structure_prediction as sp

    protein = _insert_protein(db, accession="P70013")
    fake = _write_executable(tmp_path, "run_openfold", SLEEPING)
    with pytest.raises(ModelInferenceError, match="timed out"):
        sp.predict_structure_openfold3(
            db, settings, protein.id, executable=str(fake), timeout_seconds=0.3
        )
    execution = db.query(ModelExecution).filter_by(model_name="openfold3").one()
    assert execution.status == "failed"


# -- Boltz-2 runner ------------------------------------------------------------------------


def test_boltz_input_variants() -> None:
    from enzyme_x.protein_intelligence.interactions import build_boltz_input

    ligand = build_boltz_input(target_sequence="MKT", ligand_smiles="CCO")
    assert ligand["properties"] == [{"affinity": {"binder": "L", "target": "A"}}]
    assert ligand["sequences"][0]["protein"]["msa"] == "empty"
    assert ligand["sequences"][1]["ligand"]["smiles"] == "CCO"

    partner = build_boltz_input(target_sequence="MKT", partner_sequence="AAA", use_msa_server=True)
    assert "properties" not in partner
    assert partner["sequences"][1]["protein"]["id"] == "B"
    assert "msa" not in partner["sequences"][0]["protein"]

    with pytest.raises(DataValidationError):
        build_boltz_input(target_sequence="MKT")
    with pytest.raises(DataValidationError):
        build_boltz_input(target_sequence="MKT", ligand_smiles="CCO", partner_sequence="AAA")


def test_boltz_missing_binary_is_honest(db, settings, monkeypatch) -> None:
    import enzyme_x.protein_intelligence.interactions as ix

    protein = _insert_protein(db, accession="P70021")
    monkeypatch.setattr(ix.shutil, "which", lambda _: None)
    with pytest.raises(ModelNotInstalledError, match="Boltz executable not found"):
        ix.predict_interaction(db, settings, protein.id, ligand_smiles="CCO")


def test_boltz_fake_binary_ligand_run(db, settings, tmp_path) -> None:
    import enzyme_x.protein_intelligence.interactions as ix

    protein = _insert_protein(db, accession="P70022")
    fake = _write_executable(tmp_path, "boltz", FAKE_BOLTZ)
    result = ix.predict_interaction(
        db, settings, protein.id, ligand_smiles="CCO", executable=str(fake)
    )

    assert result["status"] == "completed"
    assert result["affinity"]["affinity_pred_value"] == -1.23
    assert result["affinity"]["affinity_probability_binary"] == 0.87
    assert result["confidence"]["confidence_score"] == 0.91
    row = db.query(ProteinStructure).filter_by(source="boltz2").one()
    assert row.protein_id == protein.id
    assert row.classification == "predicted"
    execution = db.query(ModelExecution).filter_by(model_name="boltz2").one()
    assert execution.status == "completed"
    assert "computational hypothesis" in json.dumps(execution.log)


def test_boltz_requires_exactly_one_partner(db, settings) -> None:
    import enzyme_x.protein_intelligence.interactions as ix

    with pytest.raises(DataValidationError):
        ix.predict_interaction(db, settings, "whatever")
    with pytest.raises(DataValidationError):
        ix.predict_interaction(
            db, settings, "whatever", ligand_smiles="CCO", partner_identifier="P1"
        )
