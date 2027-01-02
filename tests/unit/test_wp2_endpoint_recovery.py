"""WP2: the four discarded classes — classified, proposed, never silently merged."""

from __future__ import annotations

import pytest

from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.prediction.data.endpoint_audit import audit_endpoints, render
from enzyme_x.prediction.data.relative_activity import (
    Reference,
    compute_relative_activity,
    references_from_settings,
    resolve_reference,
)
from enzyme_x.prediction.data.units import classify, convert
from enzyme_x.prediction.targets.registry import get_target, list_targets, map_endpoint

# -- units -----------------------------------------------------------------------------


def test_umol_per_ml_converts_because_it_is_millimolar() -> None:
    # The exact string the tpa_release build rejected as unknown_unit:µmol/mL.
    result = convert(140.0, "µmol/mL", expected_dimension="molar_concentration")
    assert result.ok and result.normalized_value == pytest.approx(140.0)
    assert result.method_id == "micromolar_per_ml_to_millimolar"
    assert "µmol/mL = mmol/L = mM" in result.method


@pytest.mark.parametrize(
    "unit,dimension",
    [
        ("mmol/mol enzyme", "molar_per_enzyme_amount"),
        ("mg TAeq h^-1 mg enzyme^-1", "mass_rate_per_enzyme_mass"),
        ("mg", "mass_unspecified"),
        ("furlongs", None),
    ],
)
def test_rate_and_per_enzyme_units_are_classified_not_converted(
    unit: str, dimension: str | None
) -> None:
    info = classify(unit)
    assert info["dimension"] == dimension
    assert info["convertible"] is False
    if dimension is not None:
        # A named dimension still refuses to become a concentration.
        result = convert(1.0, unit, expected_dimension="molar_concentration")
        assert not result.ok
        assert result.reason == f"non_convertible_unit:{unit}"
    else:
        assert info["reason"] == f"unknown_unit:{unit}"


# -- targets ---------------------------------------------------------------------------


def test_the_new_targets_are_registered_separately() -> None:
    enabled = {target.id for target in list_targets(enabled_only=True)}
    assert enabled == {
        "pet_mass_loss",
        "tpa_release",
        "mhet_release",
        "aromatic_release_total",
        "tpa_release_rate",
        "tpa_per_enzyme_rate",
        "mhet_release_rate",
        "pet_mass_loss_rate",
    }
    auxiliary = get_target("melting_temperature")
    assert auxiliary is not None and auxiliary.enabled is False
    assert get_target("optimal_temperature").enabled is False
    # Nothing was merged into the concentration targets.
    assert get_target("tpa_release").canonical_unit == "mM"
    assert get_target("aromatic_release_total").canonical_unit == "mM"


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("total aromatic release", "aromatic_release_total"),
        ("tpa+mhet release", "aromatic_release_total"),
        ("sum of tpa and mhet", "aromatic_release_total"),
        ("conversion %", "pet_mass_loss"),
        ("weight_loss", "pet_mass_loss"),
    ],
)
def test_explicit_sums_and_weight_loss_map(endpoint: str, expected: str) -> None:
    target, reason = map_endpoint(
        endpoint, substrate_abbreviation="PET", material_category="polymer"
    )
    assert reason == "eligible"
    assert target is not None and target.id == expected


def test_mentioning_both_products_without_a_sum_marker_stays_ambiguous() -> None:
    target, reason = map_endpoint(
        "TPA and MHET concentration", substrate_abbreviation="PET", material_category="polymer"
    )
    assert target is None and reason == "ambiguous_endpoint_tpa_and_mhet"


def test_a_disabled_target_never_captures_an_endpoint() -> None:
    target, reason = map_endpoint("Tm", substrate_abbreviation="PET", material_category="polymer")
    assert target is None and reason == "no_target_definition_for_endpoint"


# -- audit -----------------------------------------------------------------------------


@pytest.fixture()
def corpus(db):
    substrate = Substrate(
        name="PET film", abbreviation="PET", material_category="polymer", source="synthetic_test"
    )
    publication = Publication(doi="10.0000/wp2.0", title="WP2", source="synthetic_test")
    db.add_all([substrate, publication])
    db.flush()
    protein = Protein(
        name="WP2_enzyme",
        sequence="ACDEFGHIKLMNPQRSTVWY" * 6,
        uniprot_accession="WP2000001",
        source="synthetic_test",
        source_id="WP2-1",
    )
    db.add(protein)
    db.flush()

    counter = {"n": 0}

    def add(endpoint: str, unit: str, value: float = 1.0) -> None:
        counter["n"] += 1
        db.add(
            Experiment(
                protein_id=protein.id,
                publication_id=publication.id,
                substrate_id=substrate.id,
                endpoint=endpoint,
                value=value,
                unit=unit,
                material_name="PET film",
                material_category="polymer",
                source="synthetic_test",
                source_record_id=f"wp2-{counter['n']}",
                evidence_status="experimental",
                evidence_type="experimental",
            )
        )

    add("TPA and MHET concentration", "mM")
    add("TPA and MHET concentration", "mM")
    add("total aromatic release", "mM")
    add("activity", "mg TAeq h^-1 mg enzyme^-1")
    add("specific activity", "mmol/mol enzyme")
    add("product formation", "mg")
    add("enzyme_half_life", "h")
    add("Tm", "°C")
    add("TPA concentration", "µmol/mL", value=50.0)
    db.commit()
    return protein


def test_the_audit_answers_the_question_per_endpoint_string(corpus, db) -> None:
    report = audit_endpoints(db)
    rows = {(row["endpoint"], row["unit"]): row for row in report["rows"]}

    ambiguous = rows[("TPA and MHET concentration", "mM")]
    assert ambiguous["records"] == 2
    assert ambiguous["reason"] == "ambiguous_endpoint_tpa_and_mhet"
    assert ambiguous["proposed_target"] == "aromatic_release_total"
    assert ambiguous["automatic"] is False
    assert "separately" in ambiguous["proposal_requires"]

    total = rows[("total aromatic release", "mM")]
    assert total["mapped_target"] == "aromatic_release_total"

    rate = rows[("activity", "mg TAeq h^-1 mg enzyme^-1")]
    assert rate["dimension"] == "mass_rate_per_enzyme_mass"
    assert rate["unit_reason"] == (
        "mass-specific reaction rate; report as a rate endpoint, never as a concentration"
    )
    assert rate["unit_convertible"] is False
    assert rate["proposed_target"] == "activity_rate"

    per_enzyme = rows[("specific activity", "mmol/mol enzyme")]
    assert per_enzyme["dimension"] == "molar_per_enzyme_amount"
    assert per_enzyme["proposed_target"] == "enzyme_normalised_yield"

    mass = rows[("product formation", "mg")]
    assert mass["dimension"] == "mass_unspecified"

    thermostability = rows[("Tm", "°C")]
    assert "melting_temperature" in (thermostability["proposed_target"] or "")

    micromolar = rows[("TPA concentration", "µmol/mL")]
    assert micromolar["unit_convertible"] is True
    assert micromolar["mapped_target"] == "tpa_release"

    assert report["corpus"]["experiments"] == sum(row["records"] for row in report["rows"])
    assert report["gates"]["min_proteins"] == 10
    assert "never editing rows in place" in " ".join(report["notes"])


def test_the_rendered_table_names_records_dimension_and_proposal(corpus, db) -> None:
    text = render(audit_endpoints(db))
    assert "endpoint audit" in text
    assert "ambiguous_endpoint_tpa_and_mhet" in text
    assert "advisory" in text
    assert "mass_rate_per_enzyme_mass" in text


def test_an_empty_corpus_says_so_instead_of_inventing_rows(db) -> None:
    report = audit_endpoints(db)
    assert report["corpus"]["experiments"] == 0
    assert report["rows"] == []
    assert "no experiments in this database" in render(report)


# -- relative activity -----------------------------------------------------------------

REF_SEQUENCE = "ACDEFGHIKLMNPQRSTVWY" * 6
# One residue changed: still the same protein lineage (identity >= 0.95) but not the reference.
VARIANT_A = "ACDEFGHIKLMNPQRSTVWY" * 5 + "ACDEFGHIKLMNPQRSTVWF"
VARIANT_B = "ACDEFGHIKLMNPQRSTVWY" * 5 + "ACDEFGHIKLMNPQRSTVWG"
REFERENCES = [
    Reference(label="IsPETase WT", accession="REF0001", sequence=REF_SEQUENCE),
]


def _row(key: str, value: float, sequence: str, publication: str = "pub-1") -> dict:
    return {
        "row_key": key,
        "value": value,
        "sequence": sequence,
        "publication_id": publication,
        "assay_method": "HPLC",
        "conditions": {"temperature_c": 30.0, "ph": 7.0},
    }


def test_each_row_is_divided_by_the_reference_in_its_own_block() -> None:
    report = compute_relative_activity(
        [
            _row("ref", 2.0, REF_SEQUENCE),
            _row("var-a", 1.0, VARIANT_A),
            _row("var-b", 3.0, VARIANT_B),
        ],
        REFERENCES,
    )
    values = {row.row_key: row.as_dict() for row in report.rows}
    assert values["ref"]["relative_value"] == pytest.approx(1.0)
    assert values["var-b"]["relative_value"] == pytest.approx(1.5)
    assert values["var-a"]["reference_label"] == "IsPETase WT"
    assert values["var-a"]["reference_accession"] == "REF0001"
    assert values["var-a"]["reference_identity"] < 1.0
    assert values["var-a"]["reference_identity"] >= 0.95
    assert values["var-a"]["identity_method"] == "global_alignment_identity"
    assert report.as_dict()["usable"] == 3


def test_a_row_without_a_reference_in_its_block_is_refused() -> None:
    other = "YYYYYYYYYYYYYYYYYYYY" * 6
    report = compute_relative_activity(
        [_row("ref", 2.0, REF_SEQUENCE), _row("noise", 1.0, other)], REFERENCES
    )
    refused = {row.row_key: row.reason for row in report.rows}
    assert refused["noise"] == "no_reference_in_block"
    assert "no_reference_in_block" in report.refused_by_reason


def test_a_name_is_not_an_identity() -> None:
    # Same length and composition but shuffled: k-mer similarity, well under 0.95.
    shuffled = "YWVTSRQPNMLKIHGFEDCA" * 6
    reference, identity, _ = resolve_reference(shuffled, REFERENCES)
    assert reference is None and identity is None


def test_blocks_are_separated_by_publication() -> None:
    # pub-1 reference = 2.0, pub-2 reference = 8.0: the same variant value gives different ratios.
    report = compute_relative_activity(
        [
            _row("ref-pub1", 2.0, REF_SEQUENCE, publication="pub-1"),
            _row("var-pub1", 1.0, VARIANT_A, publication="pub-1"),
            _row("ref-pub2", 8.0, REF_SEQUENCE, publication="pub-2"),
            _row("var-pub2", 1.0, VARIANT_A, publication="pub-2"),
        ],
        REFERENCES,
    )
    values = {row.row_key: row.relative_value for row in report.rows}
    assert report.blocks == 2
    assert values["var-pub1"] == pytest.approx(0.5)
    assert values["var-pub2"] == pytest.approx(0.125)


def test_disagreeing_reference_measurements_are_refused_not_averaged() -> None:
    report = compute_relative_activity(
        [
            _row("ref-a", 2.0, REF_SEQUENCE),
            _row("ref-b", 4.0, REF_SEQUENCE),
            _row("var", 1.0, VARIANT_A),
        ],
        REFERENCES,
    )
    reasons = {row.row_key: row.reason for row in report.rows}
    assert reasons["var"] == "ambiguous_reference_value"


def test_the_reference_list_is_configuration_and_ships_empty() -> None:
    class Settings:
        relative_activity_references: list[dict] = []

    assert references_from_settings(Settings()) == []
    populated = references_from_settings(
        type(
            "S",
            (),
            {
                "relative_activity_references": [
                    {"label": "LCC-ICCG", "accession": "REF0002", "sequence": "AAAA"}
                ]
            },
        )()
    )
    assert populated[0].label == "LCC-ICCG"
