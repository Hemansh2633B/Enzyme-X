"""Integration tests: protein intelligence service/API/CLI (Phase 2).

Offline throughout: embeddings use the deterministic fixture model,
structure adapters are replaced with stubs serving fixture payloads and
synthetic coordinate files. The original Phase 1 sequence stored on the
protein must never be mutated by any Phase 2 operation.
"""

from __future__ import annotations

import pytest

from enzyme_x.database.protein_models import (
    ModelExecution,
    ProteinEmbedding,
    ProteinFeatureSet,
    ProteinStructure,
    SequenceAnalysis,
)
from enzyme_x.database.protein_models import (
    StructureAnalysis as SA,
)
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
from enzyme_x.protein_intelligence.embeddings.fixture import FixtureEmbeddingModel
from enzyme_x.protein_intelligence.service import ProteinIntelligenceService
from enzyme_x.protein_intelligence.structures.alphafold import parse_alphafold_entry
from enzyme_x.protein_intelligence.structures.rcsb import parse_rcsb_entry

FIXTURE_CFG = EmbeddingModelConfig(
    model_name="fixture-test",
    model_id="enzyme-x/fixture-test-v0",
    device="cpu",
    dtype="float32",
    local_files_only=True,
)


class FakeRCSB:
    def __init__(self, record, cif_bytes: bytes) -> None:
        self._record = record
        self._bytes = cif_bytes

    async def search_structures(self, *, uniprot_accession=None, sequence=None, limit=5):
        return [self._record]

    async def download_cif(self, pdb_id: str) -> bytes:
        return self._bytes

    async def close(self) -> None:
        pass


class FakeAlphaFold:
    def __init__(self, record, cif_bytes: bytes) -> None:
        self._record = record
        self._bytes = cif_bytes
        self.requested_url: str | None = None

    async def get_predictions(self, accession: str):
        return [self._record]

    async def download_url(self, url: str) -> bytes:
        self.requested_url = url
        return self._bytes

    async def close(self) -> None:
        pass


class FailingRCSB:
    async def search_structures(self, **kwargs):
        from enzyme_x.core.exceptions import EnzymeXError

        raise EnzymeXError("rcsb unavailable (test)")

    async def close(self) -> None:
        pass


@pytest.fixture()
def service(db, settings, make_protein) -> ProteinIntelligenceService:
    make_protein()
    return ProteinIntelligenceService(db, settings=settings)


# -- validation + features ------------------------------------------------------------
def test_validate_persists_and_never_mutates_original(db, service) -> None:
    report = service.validate_protein("A0A0K8P6T7")
    assert report["is_valid"] is True
    assert report["sequence_sha256"]
    assert db.query(SequenceAnalysis).count() == 1
    # Idempotent: second validation reuses the row.
    again = service.validate_protein("A0A0K8P6T7")
    assert again["sequence_analysis_id"] == report["sequence_analysis_id"]
    assert db.query(SequenceAnalysis).count() == 1
    stored = service.proteins.by_uniprot_accession("A0A0K8P6T7")
    assert stored.sequence.startswith("MKTAYIAK")


def test_analyze_persists_feature_set(db, service) -> None:
    result = service.analyze_protein("A0A0K8P6T7")
    assert len(result["features"]) == 43
    assert db.query(ProteinFeatureSet).count() == 1
    row = db.query(ProteinFeatureSet).one()
    assert row.category == "sequence_descriptor"
    assert row.descriptor_count == 43
    assert row.artifact_path and row.artifact_checksum
    # Re-analysis overwrites the same feature set (no duplicates).
    service.analyze_protein("A0A0K8P6T7")
    assert db.query(ProteinFeatureSet).count() == 1
    features = service.get_features("A0A0K8P6T7")
    assert len(features) == 43
    assert features[0].sequence_sha256 == row.sequence_sha256


# -- embeddings ----------------------------------------------------------------------------
def test_embedding_create_reuse_force(db, service, settings) -> None:
    first = service.generate_embedding(
        "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=FIXTURE_CFG
    )
    assert first["created"] is True
    assert first["dimension"] == 16
    assert first["model_type"] == "test_fixture"
    second = service.generate_embedding(
        "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=FIXTURE_CFG
    )
    assert second["reused"] is True
    assert second["embedding_id"] == first["embedding_id"]
    assert db.query(ProteinEmbedding).count() == 1
    artifact = settings.embeddings_dir / first["artifact_path"]
    assert artifact.exists()
    # Force recomputes in place (same identity, same row).
    forced = service.generate_embedding(
        "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=FIXTURE_CFG, force=True
    )
    assert forced["recomputed"] is True
    assert forced["embedding_id"] == first["embedding_id"]
    assert db.query(ProteinEmbedding).count() == 1


def test_embedding_batch_partial_failure_isolated(db, service) -> None:
    outcome = service.generate_embeddings_batch(
        ["A0A0K8P6T7", "DOESNOTEXIST", "A0A0K8P6T7"],
        model=FixtureEmbeddingModel(),
        config=FIXTURE_CFG,
    )
    assert outcome["status"] == "partial"
    assert outcome["success_count"] == 2
    assert outcome["failed_count"] == 1
    assert db.query(ModelExecution).count() == 1
    execution = db.query(ModelExecution).one()
    assert execution.input_count == 3
    assert len(execution.log) == 3
    # Resumable: re-running the batch reuses the cached embedding.
    again = service.generate_embeddings_batch(
        ["A0A0K8P6T7"], model=FixtureEmbeddingModel(), config=FIXTURE_CFG
    )
    assert again["results"][0]["reused"] is True


def test_embedding_different_revision_is_different_cache_entry(db, service) -> None:
    first = service.generate_embedding(
        "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=FIXTURE_CFG
    )
    # A different pooling is a different content-addressed entry: embeddings
    # are versioned, never silently overwritten across configurations.
    cfg_pool = FIXTURE_CFG.model_copy(update={"pooling": "max"})
    other = service.generate_embedding("A0A0K8P6T7", model=FixtureEmbeddingModel(), config=cfg_pool)
    assert other["created"] is True
    assert other["cache_key"] != first["cache_key"]
    assert db.query(ProteinEmbedding).count() == 2


def test_models_info_lists_registry_without_download(db, service) -> None:
    info = service.models_info()
    names = {entry["model_name"] for entry in info}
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
    esm2 = next(e for e in info if e["model_name"] == "esm2")
    assert esm2["torch_installed"] in (True, False)  # environment-dependent, must not crash


# -- structures --------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_structure_search_download_analyze_experimental(
    db, service, rcsb_entry, rcsb_entity, tiny_cif, settings
) -> None:
    record = parse_rcsb_entry(rcsb_entry, [rcsb_entity])
    fake = FakeRCSB(record, tiny_cif.read_bytes())
    results = await service.search_structures("A0A0K8P6T7", sources=("rcsb",), rcsb_adapter=fake)
    assert len(results) == 1
    assert results[0]["classification"] == "experimental"
    assert db.query(ProteinStructure).count() == 1

    downloaded = await service.download_structure(
        "A0A0K8P6T7", source="rcsb_pdb", external_id="5XJH", rcsb_adapter=fake
    )
    assert downloaded["classification"] == "experimental"
    assert downloaded["coordinate_checksum"]
    assert (settings.structures_dir / downloaded["coordinate_path"]).exists()

    analysis = service.analyze_structure("A0A0K8P6T7", source="rcsb_pdb", external_id="5XJH")
    assert analysis["classification"] == "experimental"
    assert analysis["confidence_kind"] == "bfactor"
    assert analysis["coverage"] == pytest.approx(8 / 50)
    assert db.query(SA).count() == 1
    row = db.query(SA).one()
    assert row.missing_residues == [[9, 50]]
    assert row.confidence_kind == "bfactor"


@pytest.mark.asyncio
async def test_structure_search_predicted_keeps_plddt_separate(
    db, service, alphafold_prediction, tiny_cif
) -> None:
    record = parse_alphafold_entry(alphafold_prediction[0])
    fake = FakeAlphaFold(record, tiny_cif.read_bytes())
    results = await service.search_structures(
        "A0A0K8P6T7", sources=("alphafold",), alphafold_adapter=fake
    )
    assert results[0]["classification"] == "predicted"
    assert results[0]["model_version"] == "v6"
    # Coordinate URL from the prediction payload is persisted for download.
    row = db.query(ProteinStructure).one()
    assert row.confidence_metadata["coordinate_url"].endswith("-model_v6.cif")

    downloaded = await service.download_structure(
        "A0A0K8P6T7",
        source="alphafold_db",
        external_id="AF-A0A0K8P6T7-F1",
        model_version="v6",
        alphafold_adapter=fake,
    )
    assert fake.requested_url is not None and fake.requested_url.endswith("-model_v6.cif")
    assert downloaded["classification"] == "predicted"

    analysis = service.analyze_structure(
        "A0A0K8P6T7", source="alphafold_db", external_id="AF-A0A0K8P6T7-F1", model_version="v6"
    )
    assert analysis["confidence_kind"] == "plddt"
    assert analysis["confidence"]["low_confidence_regions_1based"] == [[4, 5]]


@pytest.mark.asyncio
async def test_structure_search_failure_isolated_per_source(db, service) -> None:
    results = await service.search_structures(
        "A0A0K8P6T7", sources=("rcsb",), rcsb_adapter=FailingRCSB()
    )
    assert results == []
    assert db.query(ProteinStructure).count() == 0


# -- profile --------------------------------------------------------------------------------------
def test_profile_categories_stay_separate(db, service) -> None:
    service.analyze_protein("A0A0K8P6T7")
    service.generate_embedding("A0A0K8P6T7", model=FixtureEmbeddingModel(), config=FIXTURE_CFG)
    profile = service.get_profile("A0A0K8P6T7")
    categories = profile["categories"]
    assert len(categories["sequence_descriptor"]) == 43
    assert len(categories["protein_embedding"]) == 1
    assert categories["protein_embedding"][0]["model_type"] == "test_fixture"
    assert profile["protein"]["sequence_sha256"]
    assert any(
        "not enzyme activities" in n.lower() or "not experimental" in n.lower()
        for n in profile["scientific_notes"]
    )


def test_export_bundle_and_csv(db, service, settings, tmp_path) -> None:
    from enzyme_x.protein_intelligence.consolidation.profile import (
        export_descriptors_csv,
        export_embedding_bundle,
        export_profile_json,
    )

    service.analyze_protein("A0A0K8P6T7")
    created = service.generate_embedding(
        "A0A0K8P6T7", model=FixtureEmbeddingModel(), config=FIXTURE_CFG
    )
    row = db.query(ProteinEmbedding).one()
    record = {
        "id": row.id,
        "protein_id": row.protein_id,
        "sequence_sha256": row.sequence_sha256,
        "model_name": row.model_name,
        "model_id": row.model_id,
        "model_revision": row.model_revision,
        "tokenizer_revision": row.tokenizer_revision,
        "dimension": row.dimension,
        "pooling": row.pooling,
        "layer_index": row.layer_index,
        "dtype": row.dtype,
        "model_type": row.model_type,
        "artifact_path": row.artifact_path,
        "artifact_checksum": row.artifact_checksum,
    }
    dest = tmp_path / "bundle"
    bundle = export_embedding_bundle(record, settings.embeddings_dir, dest)
    assert (dest / "pooled.npy").exists()
    assert (dest / "metadata.json").exists()
    import json as _json

    meta = _json.loads((dest / "metadata.json").read_text())
    assert meta["model_revision"] == created["model_revision"]
    assert meta["artifact_checksum_sha256"] == row.artifact_checksum
    assert "not experimental activity" in meta["label"]
    _ = bundle

    csv_info = export_descriptors_csv(service.get_features("A0A0K8P6T7"), tmp_path / "f.csv")
    assert csv_info["descriptor_count"] == 43
    json_info = export_profile_json(service.get_profile("A0A0K8P6T7"), tmp_path / "p.json")
    assert json_info["checksum_sha256"]
