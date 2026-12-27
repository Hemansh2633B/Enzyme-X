"""Sprint 2/3 service-level tests (mocked, offline).

Covers the batched embedding engine through the real service/DB stack,
structural-feature extraction/persistence (experimental vs predicted
kept apart), Chai-1/AF3 runner registration, and multimodal profiles.
Synthetic sequences/structures only — these verify plumbing and
provenance, never scientific accuracy.
"""

from __future__ import annotations

import json
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

from enzyme_x.database.models import Protein
from enzyme_x.database.protein_models import ModelExecution, ProteinFeatureSet, ProteinStructure
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP"


def _insert_protein(db, accession: str, sequence: str | None = SEQ) -> Protein:
    protein = Protein(
        name=f"Sprint23 {accession}",
        uniprot_accession=accession,
        sequence=sequence,
        sequence_length=len(sequence) if sequence else None,
        source="synthetic_test",
        source_id=f"s23-{accession}",
    )
    db.add(protein)
    db.commit()
    return protein


def _write_executable(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    script.chmod(0o755)
    return script


# -- minimal PDB writer ------------------------------------------------------------


def _atom(serial: int, name: str, resname: str, chain: str, resseq: int, b: float) -> str:
    x = float(serial)
    elem = name[0]
    return (
        f"ATOM  {serial:5d} {name:^4s} {resname:>3s} {chain}{resseq:4d}    "
        f"{x:8.3f}{x:8.3f}{x:8.3f}{1.00:6.2f}{b:6.2f}          {elem:>2s}"
    )


def _pdb_text(b_factors: tuple[float, float, float] = (90.0, 60.0, 30.0)) -> bytes:
    lines: list[str] = []
    serial = 1
    for resseq, resname in enumerate(("ALA", "MET", "GLY"), start=1):
        for atom_name in ("N", "CA", "C", "O"):
            b = b_factors[resseq - 1] if atom_name == "CA" else 10.0
            lines.append(_atom(serial, atom_name, resname, "A", resseq, b))
            serial += 1
    lines.append("TER")
    lines.append("END")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _store_structure(db, settings, protein, *, source, external_id, classification, data):
    from enzyme_x.protein_intelligence.structures.store import StructureStore

    store = StructureStore(settings.structures_dir)
    stored = store.save_bytes(
        source=source,
        external_id=external_id,
        model_version="test-v1",
        kind="coordinate",
        data=data,
        format="pdb",
    )
    row = ProteinStructure(
        protein_id=protein.id,
        external_id=external_id,
        source=source,
        classification=classification,
        model_version="test-v1",
        coordinate_path=stored["relative_path"],
        coordinate_checksum=stored["checksum_sha256"],
        coordinate_format="pdb",
        sequence_mapping_status="unmapped",
    )
    db.add(row)
    db.commit()
    return row


# -- batched embeddings through the service ------------------------------------------


def test_service_batch_engine_isolates_and_reuses(db, settings) -> None:
    p1 = _insert_protein(db, "P23B01")
    p2 = _insert_protein(db, "P23B02")
    p3 = _insert_protein(db, "P23B03", sequence=None)
    service = ProteinIntelligenceService(db, settings=settings)
    config = EmbeddingModelConfig(model_name="fixture-test", model_id="fixture-test")

    result = service.generate_embeddings_batch(
        [p1.uniprot_accession, p3.uniprot_accession, p2.uniprot_accession], config=config
    )
    assert result["success_count"] == 2
    assert result["failed_count"] == 1
    assert "batch_plan" in result
    # Input order preserved among successes. p1/p2 share an identical
    # sequence, so p2 is a same-batch cache reuse (exactly like the legacy
    # sequential loop behaved) rather than a duplicate insert.
    assert [r["protein_id"] for r in result["results"]] == [p1.id, p2.id]
    assert result["results"][0]["created"] is True
    assert result["results"][1]["reused"] is True

    again = service.generate_embeddings_batch(
        [p1.uniprot_accession, p3.uniprot_accession, p2.uniprot_accession], config=config
    )
    assert again["success_count"] == 2 and again["failed_count"] == 1
    assert all(r["reused"] for r in again["results"])


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, device):
        return self

    def numpy(self):
        return self._arr


def test_service_esmc_embeddings_with_fake_package(db, settings, monkeypatch) -> None:
    esm_pkg = types.ModuleType("esm")
    models_mod = types.ModuleType("esm.models")
    esmc_mod = types.ModuleType("esm.models.esmc")

    class _Tokenizer:
        def __call__(self, sequences, return_tensors="pt", padding=True):
            rows = [[1] + [7] * len(s) + [3] for s in sequences]
            width = max(len(r) for r in rows)
            return {
                "input_ids": [r + [0] * (width - len(r)) for r in rows],
                "attention_mask": [[1] * len(r) + [0] * (width - len(r)) for r in rows],
            }

    class _Model:
        def __init__(self):
            self.config = types.SimpleNamespace(_name_or_path="biohub/ESMC-300M")
            self.device = "cpu"

        @classmethod
        def from_pretrained(cls, name, **kw):
            return cls()

        def __call__(self, input_ids=None, attention_mask=None, output_hidden_states=False):
            width = len(input_ids[0])
            states = [
                _FakeTensor(np.ones((len(input_ids), width, 16), dtype=np.float32))
                for _ in range(31)
            ]
            return types.SimpleNamespace(hidden_states=states)

    esmc_mod.EsmcForMaskedLM = _Model
    esmc_mod.EsmcTokenizer = _Tokenizer
    esm_pkg.models = models_mod
    monkeypatch.setitem(sys.modules, "esm", esm_pkg)
    monkeypatch.setitem(sys.modules, "esm.models", models_mod)
    monkeypatch.setitem(sys.modules, "esm.models.esmc", esmc_mod)

    protein = _insert_protein(db, "P23E01")
    service = ProteinIntelligenceService(db, settings=settings)
    config = EmbeddingModelConfig(model_name="esmc-300m", model_id="biohub/ESMC-300M", device="cpu")
    outcome = service.generate_embedding(protein.id, config=config)
    assert outcome["created"] is True
    assert outcome["dimension"] == 16
    assert outcome["model_name"] == "esmc-300m"


# -- structural feature engine ---------------------------------------------------------


def test_structural_features_engine_namespaces(db, settings) -> None:
    protein = _insert_protein(db, "P23S01", sequence="AMG")
    predicted = _store_structure(
        db,
        settings,
        protein,
        source="esmfold2_fast",
        external_id="P23S01-esmfold2_fast-1",
        classification="predicted",
        data=_pdb_text(),
    )
    experimental = _store_structure(
        db,
        settings,
        protein,
        source="rcsb_pdb",
        external_id="9ZZZ",
        classification="experimental",
        data=_pdb_text(),
    )
    service = ProteinIntelligenceService(db, settings=settings)

    pred_features = service.extract_structural_features(
        protein.id,
        source=predicted.source,
        external_id=predicted.external_id,
        model_version="test-v1",
    )
    assert pred_features["classification"] == "predicted"
    assert pred_features["confidence_kind"] == "plddt"
    assert pred_features["descriptor_values"]["confidence_plddt_mean"] == pytest.approx(60.0)
    assert pred_features["descriptor_values"]["plddt_fraction_gt90"] == pytest.approx(1 / 3)
    assert pred_features["coverage"] == pytest.approx(1.0)

    exp_features = service.extract_structural_features(
        protein.id,
        source=experimental.source,
        external_id=experimental.external_id,
        model_version="test-v1",
    )
    assert exp_features["confidence_kind"] == "bfactor"
    assert "confidence_bfactor_mean" in exp_features["descriptor_values"]
    assert "confidence_plddt_mean" not in exp_features["descriptor_values"]
    # Distinct rows (per-structure schema versions) — never overwritten into each other.
    assert pred_features["feature_schema_version"] != exp_features["feature_schema_version"]
    rows = (
        db.query(ProteinFeatureSet)
        .filter(ProteinFeatureSet.feature_schema_version.like("structural-features-v1%"))
        .all()
    )
    assert len(rows) == 2
    for row in rows:
        assert (settings.data_dir / row.artifact_path).exists()

    profile = service.get_profile(protein.id)
    structural = profile["categories"]["structural_features"]
    assert {item["classification"] for item in structural} == {"predicted", "experimental"}


def test_structural_features_tool_layers_warn_not_fabricate(db, settings, tmp_path) -> None:
    protein = _insert_protein(db, "P23S02", sequence="AMG")
    row = _store_structure(
        db,
        settings,
        protein,
        source="rcsb_pdb",
        external_id="8ZZZ",
        classification="experimental",
        data=_pdb_text(),
    )
    service = ProteinIntelligenceService(db, settings=settings)
    result = service.extract_structural_features(
        protein.id,
        source=row.source,
        external_id=row.external_id,
        model_version="test-v1",
        run_dssp=True,
        run_freesasa=True,
    )
    # Binaries are absent in this sandbox: explicit warnings, no invented values.
    assert result["tools_used"]["dssp"] is False
    assert any("DSSP requested but unavailable" in w for w in result["warnings"])
    assert "dssp_helix_fraction" not in result["descriptor_values"]


def test_multimodal_profile_groups(db, settings) -> None:
    protein = _insert_protein(db, "P23M01", sequence="AMG")
    _store_structure(
        db,
        settings,
        protein,
        source="rcsb_pdb",
        external_id="7ZZZ",
        classification="experimental",
        data=_pdb_text(),
    )
    service = ProteinIntelligenceService(db, settings=settings)
    service.extract_structural_features(
        protein.id, source="rcsb_pdb", external_id="7ZZZ", model_version="test-v1"
    )
    profile = service.get_multimodal_profile(protein.id)
    groups = profile["groups"]
    assert profile["profile_version"] == "multimodal-profile-v1"
    assert groups["structural_features"], "structural features group must be populated"
    assert groups["embeddings"] == {}  # absent modality reported, not imputed
    assert groups["interaction_hypotheses"] == []
    manifest = profile["fusion_manifest"]
    assert manifest["groups"]["embeddings"]["present"] is False
    assert manifest["groups"]["structural_features"]["present"] is True


# -- structure/interaction runners ------------------------------------------------------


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


def test_chai_service_runner_registers_hypothesis(db, settings, tmp_path) -> None:
    protein = _insert_protein(db, "P23C01")
    fake = _write_executable(tmp_path, "chai-lab", FAKE_CHAI)
    from enzyme_x.protein_intelligence.interactions import predict_interaction

    result = predict_interaction(
        db,
        settings,
        protein.id,
        ligand_smiles="CCO",
        engine="chai1",
        executable=str(fake),
    )
    assert result["engine"] == "chai1"
    row = db.query(ProteinStructure).filter_by(source="chai1").one()
    assert row.classification == "predicted"
    assert row.experimental_metadata["ligand_smiles"] == "CCO"
    execution = db.query(ModelExecution).filter_by(model_name="chai1").one()
    assert execution.status == "completed"


def test_chai_service_missing_binary_is_honest(db, settings, monkeypatch) -> None:
    protein = _insert_protein(db, "P23C02")
    import enzyme_x.model_zoo.interaction.chai1 as chai_mod

    monkeypatch.setattr(chai_mod.shutil, "which", lambda _: None)
    monkeypatch.setattr(chai_mod.importlib.util, "find_spec", lambda _: None)
    from enzyme_x.core.exceptions import ModelNotInstalledError
    from enzyme_x.protein_intelligence.interactions import predict_interaction

    with pytest.raises(ModelNotInstalledError, match="Chai-1 unavailable"):
        predict_interaction(db, settings, protein.id, ligand_smiles="CCO", engine="chai1")


FAKE_AF3 = """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
out = None
for a in args:
    if a.startswith("--output_dir="):
        out = Path(a.split("=", 1)[1])
out.mkdir(parents=True, exist_ok=True)
(out / "enzyme_x_P23A01_model.cif").write_text("data_fake\\\\n#\\\\n")
(out / "enzyme_x_P23A01_ranking_scores.csv").write_text(
    "seed,model,ranking_score,iptm,ptm,fraction_disordered,has_clash\\n1,0,0.9,0.8,0.85,0.0,0\\n"
)
(out / "enzyme_x_P23A01_summary_confidences.json").write_text(json.dumps({"ranking_score": 0.9}))
"""


def test_af3_service_runner_registers_prediction(db, settings, tmp_path) -> None:
    protein = _insert_protein(db, "P23A01")
    checkout = tmp_path / "alphafold3"
    checkout.mkdir()
    (checkout / "run_alphafold.py").write_text(FAKE_AF3, encoding="utf-8")
    model_dir = tmp_path / "params"
    model_dir.mkdir()
    from enzyme_x.protein_intelligence.structure_prediction import predict_structure_alphafold3

    result = predict_structure_alphafold3(
        db, settings, protein.id, checkout_path=checkout, model_dir=model_dir, seeds=(1,)
    )
    assert result["source"] == "alphafold3"
    assert result["confidence"]["ptm"] == pytest.approx(0.85)
    row = db.query(ProteinStructure).filter_by(source="alphafold3").one()
    assert row.classification == "predicted"
    assert "Terms of Use" in row.experimental_metadata["weights_terms"]


def test_openfold3_seeds_recorded(db, settings, tmp_path) -> None:
    protein = _insert_protein(db, "P23O01")
    fake = _write_executable(
        tmp_path,
        "run_openfold",
        """
import json
import sys
from pathlib import Path

out = None
query = None
for arg in sys.argv[1:]:
    if arg.startswith("--output_dir="):
        out = Path(arg.split("=", 1)[1])
    if arg.startswith("--query_json="):
        query = Path(arg.split("=", 1)[1])
data = json.loads(query.read_text(encoding="utf-8"))
Path("seeds_seen.json").write_text(json.dumps(data["modelSeeds"]))
out.mkdir(parents=True, exist_ok=True)
(out / "enzyme_x_P23O01_model.cif").write_text("data_fake\\\\n#\\\\n")
""",
    )
    from enzyme_x.protein_intelligence.structure_prediction import predict_structure_openfold3

    result = predict_structure_openfold3(
        db, settings, protein.id, executable=str(fake), seeds=(3, 5)
    )
    assert result["source"] == "openfold3"
    execution = db.query(ModelExecution).filter_by(model_name="openfold3").one()
    assert execution.configuration["seeds"] == [3, 5]


# -- CLI + API surface (Sprint 2/3 Phase K) -------------------------------------------


@pytest.fixture()
def cli_env(monkeypatch, settings, db, make_protein):
    make_protein(accession="P23CLI01", sequence="AMG")
    env = {
        "ENZYME_X_DATA_DIR": str(settings.data_dir),
        "ENZYME_X_DATABASE_URL": str(settings.database_url),
        "ENZYME_X_ENVIRONMENT": "test",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return env


def test_cli_models_group(cli_env) -> None:
    from typer.testing import CliRunner

    from enzyme_x.cli.main import app as cli_app

    runner = CliRunner()
    listed = runner.invoke(cli_app, ["models", "list"], env=cli_env)
    assert listed.exit_code == 0, listed.output
    assert "esmc-300m" in listed.output
    assert "alphafold3" in listed.output

    shown = runner.invoke(cli_app, ["models", "show", "esmfold2"], env=cli_env)
    assert shown.exit_code == 0, shown.output
    payload = json.loads(shown.output)
    assert payload["key"] == "esmfold2"
    assert payload["status"] == "implemented-gated"

    missing = runner.invoke(cli_app, ["models", "show", "no-such-model"], env=cli_env)
    assert missing.exit_code == 1

    info = runner.invoke(cli_app, ["models", "install-info", "alphafold3"], env=cli_env)
    assert info.exit_code == 0, info.output
    assert "Terms of Use" in info.output


def test_cli_structures_predict_unknown_engine(cli_env) -> None:
    from typer.testing import CliRunner

    from enzyme_x.cli.main import app as cli_app

    result = CliRunner().invoke(
        cli_app, ["structures", "predict", "P23CLI01", "--engine", "nope"], env=cli_env
    )
    assert result.exit_code != 0
    assert "unknown structure engine" in result.output or "nope" in result.output


def test_cli_intelligence_multimodal(cli_env) -> None:
    from typer.testing import CliRunner

    from enzyme_x.cli.main import app as cli_app

    result = CliRunner().invoke(cli_app, ["intelligence", "multimodal", "P23CLI01"], env=cli_env)
    assert result.exit_code == 0, result.output
    assert "multimodal-profile-v1" in result.output


@pytest.fixture()
def api_client(db, session_factory, settings, make_protein):
    from fastapi.testclient import TestClient

    from enzyme_x.api.main import create_app

    make_protein(accession="P23API01", sequence="AMG")
    app = create_app(settings=settings, session_factory=session_factory)
    return TestClient(app)


def test_api_model_detail_tools_and_multimodal(api_client, db, settings) -> None:
    detail = api_client.get("/api/v1/models/esmfold2")
    assert detail.status_code == 200, detail.text
    assert detail.json()["status"] == "implemented-gated"
    assert api_client.get("/api/v1/models/no-such-model").status_code == 404

    tools = api_client.get("/api/v1/tools/status")
    assert tools.status_code == 200, tools.text
    assert set(tools.json()["tools"]) >= {"foldseek", "dssp", "freesasa", "hmmer"}

    multimodal = api_client.get("/api/v1/proteins/P23API01/multimodal")
    assert multimodal.status_code == 200, multimodal.text
    body = multimodal.json()
    assert body["profile_version"] == "multimodal-profile-v1"
    assert "embeddings" in body["groups"]


def test_api_structural_features_endpoint(api_client, db, settings) -> None:
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    service = ProteinIntelligenceService(db, settings=settings)
    protein = service.get_protein("P23API01")
    _store_structure(
        db,
        settings,
        protein,
        source="esmfold2_fast",
        external_id="P23API01-esmfold2_fast-1",
        classification="predicted",
        data=_pdb_text(),
    )
    resp = api_client.post(
        "/api/v1/proteins/P23API01/structures/features",
        json={
            "source": "esmfold2_fast",
            "external_id": "P23API01-esmfold2_fast-1",
            "model_version": "test-v1",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["classification"] == "predicted"
    assert body["descriptor_values"]["confidence_plddt_mean"] == pytest.approx(60.0)
