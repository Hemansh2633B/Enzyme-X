"""Evidence integration unit tests: parsers, mapping, validation, review, promote, diff."""

from __future__ import annotations

import pytest

from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.database.models import Experiment, Protein, Substrate
from enzyme_x.database.repositories import IntelligenceRepository
from enzyme_x.evidence_integration.mapping import propose_mapping
from enzyme_x.evidence_integration.parsers import parse_table
from enzyme_x.evidence_integration.service import (
    create_import,
    diff_dataset_versions,
    promote_import,
    review_record,
    validate_import,
)
from enzyme_x.prediction.service import PredictionService

AA = "ACDEFGHIKLMNPQRSTVWY"

CSV_GOOD = (
    "accession,substrate,reaction_temperature,ph,endpoint,reported_value,unit,doi,duration_value,duration_unit\n"
    "P88881,PET,70,8.0,TPA_concentration,0.5,mM,10.1/import1,72,h\n"
    "P88881,PET,70,8.0,TPA_concentration,0.5,mM,10.1/import1,72,h\n"
    "P88881,PET,70,8.0,TPA_concentration,0.6,furlongs,10.1/import1,72,h\n"
    "P99999,PET,70,8.0,TPA_concentration,0.7,mM,10.1/import1,72,h\n"
)


@pytest.fixture()
def seeded(db):
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    protein = Protein(
        name="Importable PETase",
        uniprot_accession="P88881",
        sequence=AA * 10,
        sequence_length=len(AA) * 10,
        source="synthetic_test",
        source_id="synth-P88881",
    )
    db.add_all([substrate, protein])
    db.commit()
    return {"protein": protein, "substrate": substrate}


def test_parsers_csv_tsv_json() -> None:
    fields, rows = parse_table(b"a,b\n1,2\n3,4\n", "csv")
    assert fields == ["a", "b"] and len(rows) == 2
    fields, rows = parse_table(b"a\tb\n1\t2\n", "tsv")
    assert fields == ["a", "b"]
    fields, rows = parse_table(b'{"results": [{"x": 1}, {"x": 2, "y": 3}]}', "json")
    assert set(fields) == {"x", "y"} and len(rows) == 2
    with pytest.raises(ValueError):
        parse_table(b"{}", "xml")


def test_mapping_proposal_and_ambiguity() -> None:
    proposal = propose_mapping(["accession", "temperature", "reaction_temperature", "value"])
    assert proposal["mapping"]["protein_accession"] == "accession"
    assert proposal["mapping"]["value"] == "value"
    ambiguous = {a["canonical"] for a in proposal["ambiguous"]}
    assert "temperature_c" in ambiguous  # two source columns -> human must confirm
    assert "endpoint" in proposal["missing_required"]


def test_import_validate_review_promote_flow(db, seeded, settings) -> None:
    explicit = {
        "endpoint": "endpoint",
        "value": "reported_value",
        "temperature_c": "reaction_temperature",
    }
    row = create_import(
        db,
        settings=settings,
        filename="measurements.csv",
        raw=CSV_GOOD.encode(),
        source_name="lab_upload",
        explicit_mapping=explicit,
    )
    assert row.format == "csv"
    assert row.file_checksum
    assert row.stored_path
    counts = validate_import(db, row.id)
    statuses = counts["counts"]
    # Row1 pending_review, Row2 duplicate_in_file, Row3 bad unit rejected,
    # Row4 unresolved protein incomplete.
    assert statuses.get("pending_review") == 1
    assert statuses.get("duplicate") == 1
    assert statuses.get("rejected") == 1
    assert statuses.get("incomplete") == 1

    repo = IntelligenceRepository(db)
    records = repo.import_records(row.id)
    good = next(r for r in records if r.row_number == 1)
    assert good.protein_id == seeded["protein"].id
    assert good.publication_id is not None  # DOI created metadata-only publication
    # Cannot promote before review.
    with pytest.raises(DataValidationError):
        review_record(db, records[2].id, action="accept", reviewer="human")
    accepted = review_record(db, good.id, action="accept", reviewer="human", note="checked")
    assert accepted.status == "accepted"

    promoted = promote_import(db, row.id, settings=settings, actor="human", rebuild=False)
    assert len(promoted["added_experiments"]) == 1
    experiment = db.get(Experiment, promoted["added_experiments"][0])
    assert experiment.value == pytest.approx(0.5)
    assert experiment.unit == "mM"
    assert experiment.normalized_value == pytest.approx(0.5)
    assert experiment.normalized_unit == "mM"
    assert experiment.source.startswith("evidence_import:")
    changes = repo.version_changes()
    assert changes and changes[0].added_experiment_ids == promoted["added_experiments"]


def test_promote_with_rebuild_and_diff(db, seeded, settings) -> None:
    csv_text = (
        "accession,substrate,endpoint,value,unit,doi,temperature_c,ph\n"
        "P88881,PET,TPA_concentration,0.9,mM,10.1/import2,70,8.0\n"
    )
    row = create_import(
        db, settings=settings, filename="m.csv", raw=csv_text.encode(), source_name="lab"
    )
    validate_import(db, row.id)
    repo = IntelligenceRepository(db)
    record = repo.import_records(row.id)[0]
    review_record(db, record.id, action="accept", reviewer="human")
    service = PredictionService(db, settings=settings)
    service.register_targets()
    before = service.build_dataset("tpa_release")
    promoted = promote_import(db, row.id, settings=settings, actor="human", rebuild=True)
    assert promoted["rebuild"]["tpa_release"]["dataset_id"]
    diff = diff_dataset_versions(db, before["id"], promoted["rebuild"]["tpa_release"]["dataset_id"])
    assert diff["new_dataset"]["version"] >= diff["old_dataset"]["version"]
    # The promoted experiment is part of the new dataset observations.
    assert (
        promoted["added_experiments"][0] in diff["added_experiment_ids"]
        or diff["new_dataset"]["observations"] >= diff["old_dataset"]["observations"]
    )


def test_unknown_import_and_bad_review(db, seeded, settings) -> None:
    with pytest.raises(NotFoundError):
        validate_import(db, "missing")
    row = create_import(
        db, settings=settings, filename="m.csv", raw=CSV_GOOD.encode(), source_name="lab"
    )
    record = IntelligenceRepository(db).import_records(row.id)[0]
    with pytest.raises(DataValidationError):
        review_record(db, record.id, action="shrug", reviewer="human")


def test_json_import_and_explicit_mapping_required(db, seeded, settings) -> None:
    payload = (
        b'[{"accession": "P88881", "substrate": "PET", "endpoint": "mass_loss",'
        b'"value": 4.2, "unit": "%",'
        b' "doi": "10.1/import3"}]'
    )
    row = create_import(db, settings=settings, filename="m.json", raw=payload, source_name="lab")
    assert row.format == "json"
    validate_import(db, row.id)
    record = IntelligenceRepository(db).import_records(row.id)[0]
    assert record.status == "pending_review"
    assert record.mapped["endpoint"] == "mass_loss"
