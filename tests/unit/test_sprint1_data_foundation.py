"""Sprint 1 tests: data-quality audit, material features, dataset
versioning/immutability, leakage-safe baseline, provenance.

All DB content here is SYNTHETIC (source="synthetic_test") software-test
data; record-level tests use the official PAZy v4.2 fixtures. Nothing in
this file is presented as scientific evidence.
"""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

from enzyme_x.core.enums import MaterialCategory
from enzyme_x.core.schemas import ExperimentRecord
from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.database.prediction_models import PredictionDataset
from enzyme_x.datasets.audit import audit_by_target
from enzyme_x.datasets.importers.pazy_assays import parse_pazy_assay_payload
from enzyme_x.prediction.data.conditions import (
    CONDITION_FEATURE_SCHEMA_VERSION,
    extract_conditions,
)
from enzyme_x.prediction.service import PredictionService
from enzyme_x.services.ingestion import IngestionService

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
AA = "ACDEFGHIKLMNPQRSTVWY"


def _load(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _record(**kw) -> ExperimentRecord:
    base = {
        "endpoint": "TPA_concentration",
        "value": 0.5,
        "unit": "mM",
        "material_category": MaterialCategory.POLYMER,
        "substrate_abbreviation": "PET",
        "protein_source_id": "P1",
        "publication_doi": "10.1/synth",
        "source": "synthetic_test",
    }
    base.update(kw)
    return ExperimentRecord(**base)


# --------------------------------------------------------------------- audit


def test_per_target_audit_separates_oligomer_from_polymer() -> None:
    experiments, _ = parse_pazy_assay_payload(_load("pazy_assays.json"))
    audit = audit_by_target(experiments)
    mhet = audit["mhet_release"]
    assert mhet["raw_measurement_count"] == 1
    assert mhet["eligible_pet_polymer_count"] == 0
    assert mhet["non_polymer_categories_separated"] == {"oligomer": 1}
    assert audit["pet_mass_loss"]["eligible_pet_polymer_count"] == 1
    assert audit["tpa_release"]["eligible_pet_polymer_count"] == 1
    # No sequences on parsed records → clusters honestly unavailable.
    assert audit["tpa_release"]["distinct_sequence_clusters"] is None
    assert "unavailable" in audit["tpa_release"]["sequence_cluster_note"]


def test_official_total_products_endpoint_maps_to_no_polymer_target() -> None:
    experiments, _ = parse_pazy_assay_payload(_load("pazy_assay_example_v4_2.json"))
    audit = audit_by_target(experiments)
    assert all(v["raw_measurement_count"] == 0 for v in audit.values())


def test_audit_duplicates_conflicts_and_unit_compatibility() -> None:
    rows = [
        _record(),
        _record(),  # exact duplicate
        _record(value=0.9),  # conflict: same protein/endpoint/publication
        _record(value=900.0, unit="uM"),  # compatible after conversion
        _record(value=1.0, unit="furlongs"),  # incompatible unit
    ]
    audit = audit_by_target(rows)["tpa_release"]
    assert audit["duplicate_observations"] >= 1
    assert audit["conflicting_observations"]["groups"] >= 1
    compat = audit["unit_compatibility_eligible_numeric"]
    assert compat["compatible"] == 4
    assert compat["incompatible"] == 1
    assert any("unknown_unit" in r for r in compat["reasons"])


def test_audit_evidence_completeness_fields_present() -> None:
    experiments, _ = parse_pazy_assay_payload(_load("pazy_assay_example_v4_2.json"))
    # Total-products endpoint attaches to no target; use a direct record.
    rows = [
        _record(
            uncertainty_value=0.1,
            uncertainty_type="SD",
            replicate_n=3,
            reported_result="0.5 mM",
            value_is_digitized=False,
        )
    ]
    completeness = audit_by_target(rows)["tpa_release"]["evidence_completeness_eligible"]
    assert completeness["with_uncertainty"] == 1.0
    assert completeness["with_replicates"] == 1.0
    assert completeness["digitisation_known"] == 1.0
    assert completeness["digitized_fraction"] == 0.0
    assert experiments  # fixture parsed (used above in other tests)


# ------------------------------------------------------- material features


def test_material_features_from_official_example() -> None:
    experiments, _ = parse_pazy_assay_payload(_load("pazy_assay_example_v4_2.json"))
    conditions = extract_conditions(experiments[0])
    assert CONDITION_FEATURE_SCHEMA_VERSION == "exp-conditions-v3"
    assert conditions["crystallinity"] == 8.5
    assert conditions["morphology"] == "amorphous"
    assert conditions["material_form"] == "film"
    assert conditions["polymer_architecture"] == "linear"
    assert conditions["molecular_weight_value"] == 42000.0
    assert conditions["molecular_weight_unit"] == "g/mol"
    assert conditions["mn_value"] == 21000.0
    assert conditions["dispersity_mw_mn"] == 2.0
    assert conditions["thickness_value"] == 0.25
    assert conditions["pretreatment_steps_count"] == 1
    # Absent in the official example → stays missing, never invented.
    assert conditions["particle_size"] is None
    assert conditions["surface_area_value"] is None


def test_missing_conditions_stay_missing() -> None:
    experiments, _ = parse_pazy_assay_payload(_load("pazy_assays.json"))
    oligomer = next(e for e in experiments if e.endpoint == "MHET_concentration")
    conditions = extract_conditions(oligomer)
    assert conditions["duration_hours"] is None
    assert conditions["enzyme_loading_normalized"] is None
    assert conditions["crystallinity"] is None


# --------------------------------------------------- DB: versioning/immutab.


def _seed_synthetic_dataset(db, *, n_proteins: int = 6, n_pubs: int = 2, tag: str = "a") -> None:
    rng = random.Random(7)
    substrate = Substrate(
        name=f"PET film {tag}",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    pubs = []
    for i in range(n_pubs):
        pub = Publication(doi=f"10.1/sprint1-{tag}-{i}", source="synthetic_test")
        db.add(pub)
        pubs.append(pub)
    db.flush()
    for p in range(n_proteins):
        sequence = "".join(rng.choice(AA) for _ in range(120))
        protein = Protein(
            name=f"Synthetic PETase {p}",
            uniprot_accession=f"SYN{tag}{p:04d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"synth-{tag}-{p}",
        )
        db.add(protein)
        db.flush()
        for j in range(2):
            db.add(
                Experiment(
                    protein_id=protein.id,
                    publication_id=pubs[(p + j) % n_pubs].id,
                    substrate_id=substrate.id,
                    material_name="PET film",
                    material_category="polymer",
                    endpoint="TPA_concentration",
                    value=0.1 * (p + 1) + 0.05 * j,
                    unit="mM",
                    temperature_c=50.0,
                    ph=8.0,
                    duration_value=24.0,
                    duration_unit="h",
                    enzyme_concentration_value=1.0,
                    enzyme_concentration_unit="uM",
                    substrate_properties={"crystallinity_percent": 8.0},
                    conditions={},
                    source="synthetic_test",
                    dataset_version="4.2",
                )
            )
    db.commit()


def _service(db, settings) -> PredictionService:
    relaxed = settings.model_copy(
        update={
            "prediction_min_observations": 5,
            "prediction_min_proteins": 4,
            "prediction_min_publications": 2,
        }
    )
    service = PredictionService(db, settings=relaxed)
    service.register_targets()
    return service


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)
def test_dataset_manifest_versioning_fields(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    summary = service.build_dataset("tpa_release")
    assert summary["status"] == "ready"
    assert summary["is_synthetic"] is True
    dataset = db.get(PredictionDataset, summary["id"])
    manifest = dataset.manifest or {}
    assert manifest["transformation_version"]
    assert manifest["feature_schema_version"] == "exp-conditions-v3"
    assert manifest["conditions_schema_version"] == "exp-conditions-v3"
    assert manifest["source_version"] == "4.2"
    assert manifest["source_versions"] == {"4.2": summary["raw_experiment_count"]}
    assert manifest["included_observation_count"] == summary["observation_count"] > 0
    assert manifest["excluded_count"] >= 0
    assert manifest["dataset_checksum"] == dataset.artifact_checksum
    assert manifest["exclusion_reasons"] is not None


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)
def test_historical_dataset_is_immutable(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    first = service.build_dataset("tpa_release")
    first_row = db.get(PredictionDataset, first["id"])
    checksum_before = first_row.artifact_checksum
    count_before = first_row.observation_count
    _seed_synthetic_dataset(db, n_proteins=3, n_pubs=1, tag="b")
    second = service.build_dataset("tpa_release")
    assert second["version"] == first["version"] + 1
    db.refresh(first_row)
    assert first_row.artifact_checksum == checksum_before
    assert first_row.observation_count == count_before


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)
def test_empty_db_build_is_not_eligible_without_relaxing_gates(db, settings) -> None:
    service = _service(db, settings)
    summary = service.build_dataset("pet_mass_loss")
    assert summary["status"] == "not_eligible"
    reasons = " ".join(summary["eligibility"]["reasons"])
    assert "insufficient" in reasons


# ------------------------------------------------------------- baseline


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)
def test_baseline_evaluation_on_synthetic_ready_dataset(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    summary = service.build_dataset("tpa_release")
    assert summary["status"] == "ready"

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "baseline_evaluation.py"
    spec = importlib.util.spec_from_file_location("baseline_evaluation", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    result = module.evaluate_target(db, service.settings, "tpa_release", summary)
    assert result["status"] == "evaluated"
    for model_key in ("dummy_mean", "ridge", "random_forest", "extra_trees"):
        assert model_key in result["models"]
        cluster_metrics = result["models"][model_key].get("cluster_groupkfold")
        assert cluster_metrics is not None
        assert cluster_metrics["metrics"]["mae"] >= 0


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)
def test_grouped_splits_are_leakage_free(db, settings) -> None:
    from sklearn.model_selection import GroupKFold

    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    summary = service.build_dataset("tpa_release")
    from enzyme_x.prediction.data.builder import load_dataset_rows

    dataset = db.get(PredictionDataset, summary["id"])
    rows = load_dataset_rows(db, service.settings, dataset)
    groups = [r["cluster_key"] for r in rows]
    assert len(set(groups)) >= 3
    for train_idx, test_idx in GroupKFold(3).split(rows, groups=groups):
        train_clusters = {groups[i] for i in train_idx}
        test_clusters = {groups[i] for i in test_idx}
        assert train_clusters.isdisjoint(test_clusters)


# ------------------------------------------------------------- provenance


def test_official_example_ingestion_preserves_measurement_provenance(db) -> None:
    experiments, _ = parse_pazy_assay_payload(_load("pazy_assay_example_v4_2.json"))
    service = IngestionService(db)
    summary = service.ingest_experiments(experiments, commit=True)
    assert summary.records_created == 1
    row = db.query(Experiment).one()
    assert row.value == 125.4
    assert row.unit == "µM"
    assert row.uncertainty_value == 8.2
    assert row.uncertainty_type == "SD"
    assert row.replicate_n == 3
    assert row.value_is_digitized is False
    assert row.metric_type == "product_concentration"
    assert row.analyte == "total soluble PET hydrolysis products"
    assert row.dataset_version == "4.2"
    assert row.substrate_properties["crystallinity_percent"] == 8.5
    # Provenance record written for the experiment.
    from enzyme_x.database.models import DataProvenance

    prov = db.query(DataProvenance).filter(DataProvenance.entity_id == row.id).count()
    assert prov >= 1


def test_upsert_protein_duplicate_accession_keeps_sequence_and_records_conflict(db) -> None:
    """Two source entries sharing one UniProt accession (seen live on
    PAZy IDs 21/153 -> Q6A0I4 with different sequences) must not violate
    the UNIQUE accession constraint: the accession stays with its first
    owner, the duplicate stub still receives its sequence, and an
    annotation conflict is recorded."""
    from enzyme_x.core.schemas import ProteinRecord
    from enzyme_x.database.models import AnnotationConflict

    service = IngestionService(db)
    owner, _ = service.upsert_protein(
        ProteinRecord(
            name="OwnerEntry",
            uniprot_accession="Q6A0I4",
            sequence="AAAA",
            source="pazy",
            source_id="999",
        ),
        commit=True,
    )
    stub, _ = service.upsert_protein(
        ProteinRecord(name="StubEntry", source="pazy", source_id="21"),
        commit=True,
    )
    incoming_seq = "MANPYERGPNPTDALLEARSGPFSVSEENVSRLSASGFGGGTIYYPRENNTYGAVAISP"
    updated, created = service.upsert_protein(
        ProteinRecord(
            name="StubEntry",
            uniprot_accession="Q6A0I4",
            sequence=incoming_seq,
            source="pazy",
            source_id="21",
        ),
        commit=True,
    )
    assert not created
    assert updated.id == stub.id
    # Sequence accepted even though the accession is owned elsewhere.
    assert updated.sequence == incoming_seq
    # Accession remains unique to the owner; duplicate stub stays unset.
    assert updated.uniprot_accession is None
    db.refresh(owner)
    assert owner.uniprot_accession == "Q6A0I4"
    conflicts = (
        db.query(AnnotationConflict)
        .filter(
            AnnotationConflict.entity_id == stub.id,
            AnnotationConflict.field == "uniprot_accession",
        )
        .all()
    )
    assert len(conflicts) == 1
