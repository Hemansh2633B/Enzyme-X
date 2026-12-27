"""PAZy v4.2 parser regression tests (Phase 1).

Fixtures are the official PAZy v4.2 populated example and empty template
(retrieved 2026-12-27 from pazy.eu and vendored verbatim), plus the
repository's pre-existing simplified legacy fixture for compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enzyme_x.core.enums import MaterialCategory
from enzyme_x.datasets.importers.pazy_assays import (
    derive_endpoint,
    parse_pazy_assay_payload,
)
from enzyme_x.prediction.targets.registry import map_endpoint

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _load(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_official_v42_example_parses_one_experiment() -> None:
    experiments, metadata = parse_pazy_assay_payload(_load("pazy_assay_example_v4_2.json"))
    assert metadata["schema_version"] == "4.2"
    assert metadata["record_count"] == 1
    assert metadata["assay_count"] == 1
    assert len(experiments) == 1
    exp = experiments[0]
    # Total soluble products is its own endpoint — never TPA/MHET/mass loss.
    assert exp.endpoint == "total_soluble_pet_products_concentration"
    assert exp.metric_type == "product_concentration"
    assert exp.analyte == "total soluble PET hydrolysis products"
    assert exp.value == 125.4
    assert exp.unit == "µM"
    assert exp.normalized_value is None  # parser never converts silently
    # Uncertainty / replicates / digitisation preserved independently.
    assert exp.uncertainty_value == 8.2
    assert exp.uncertainty_type == "SD"
    assert exp.replicate_n == 3
    assert exp.replicate_n_reported == "n = 3"
    assert exp.value_is_digitized is False
    assert exp.categorical_result == "positive"
    assert exp.reported_result == "125.4 ± 8.2 µM total soluble products"
    # Protein / publication provenance.
    assert exp.protein_source_id == "999999"
    assert exp.protein_name == "Example PET hydrolase"
    assert exp.reference_role == "activity_evidence"
    assert exp.supporting_types == ["protein_characterization"]
    assert exp.is_representative is True
    # Material (assay substrate is authoritative in v4.2).
    assert exp.substrate_abbreviation == "PET"
    assert exp.material_category == MaterialCategory.POLYMER
    assert exp.material_name == "amorphous PET film"
    assert exp.substrate_properties["crystallinity_percent"] == 8.5
    assert exp.substrate_properties["mw_value"] == 42000
    assert exp.substrate_properties["mw_unit"] == "g/mol"
    assert exp.substrate_properties["dispersity_mw_mn"] == 2.0
    assert exp.substrate_properties["form"] == "film"
    steps = exp.substrate_properties["pretreatment_steps"]
    assert steps[0]["type"] == "washing"
    assert steps[0]["duration_reported"] == "10 min"
    # Conditions preserved verbatim, incl. fields with no typed column.
    assert exp.temperature_c == 50.0
    assert exp.ph == 8.0
    assert exp.duration_value == 24.0
    assert exp.duration_unit == "h"
    assert exp.enzyme_concentration_value == 1.0
    assert exp.enzyme_concentration_unit == "µM"
    assert exp.conditions["enzyme_preparation"] == "purified"
    assert exp.conditions["buffer"] == "50 mM phosphate buffer"
    assert exp.conditions["agitation_speed_rpm"] == 150
    assert exp.conditions["additional_conditions"] == {"calcium_chloride": "1 mM"}
    # Detection method structured text; evidence locator preserved.
    assert exp.assay_method == "HPLC (quantitative)"
    assert exp.source_location.locator == "Results, Figure 2"
    # Raw record preserved verbatim.
    raw = exp.raw_payload or {}
    assert raw["record"]["protein_id"] == 999999
    assert raw["assay"]["degradation_chemistry"][0]["reaction_type"] == "hydrolysis"
    assert raw["synonym_names"] == ["Example enzyme A"]
    # Total-products endpoint must NOT map onto TPA/MHET/mass-loss targets.
    target, _reason = map_endpoint(
        exp.endpoint,
        substrate_abbreviation=exp.substrate_abbreviation,
        material_category=exp.material_category.value,
    )
    assert target is None


def test_official_v42_empty_template_yields_no_experiments() -> None:
    experiments, metadata = parse_pazy_assay_payload(_load("pazy_assay_empty_template_v4_2.json"))
    assert experiments == []
    assert metadata["skipped_empty_measurements"] == 1


def test_legacy_fixture_still_parses() -> None:
    experiments, metadata = parse_pazy_assay_payload(_load("pazy_assays.json"))
    assert metadata["schema_version"] == "4.2"
    assert len(experiments) == 3
    by_endpoint = {e.endpoint: e for e in experiments}
    assert by_endpoint["mass_loss_percent"].material_category == MaterialCategory.POLYMER
    assert by_endpoint["TPA_concentration"].value == 0.14
    # Oligomer MHET assay stays oligomer (never polymer-eligible).
    assert by_endpoint["MHET_concentration"].material_category == MaterialCategory.OLIGOMER


def test_form_is_never_used_as_material_category() -> None:
    payload = {
        "schema_version": "4.2",
        "records": [
            {
                "protein_id": 7,
                "assays": [
                    {
                        "substrate": "PET",
                        "material": {"reported_name": "PET sample", "form": "film"},
                        "conditions": {},
                        "measurements": [
                            {
                                "metric_type": "mass_loss",
                                "analyte": "mass loss",
                                "value": 1.0,
                                "unit": "%",
                            }
                        ],
                    }
                ],
            }
        ],
    }
    experiments, _ = parse_pazy_assay_payload(payload)
    assert experiments[0].material_category == MaterialCategory.UNKNOWN


def test_unknown_fields_warned_not_discarded() -> None:
    payload = _load("pazy_assay_example_v4_2.json")
    payload["assays"][0]["measurements"][0]["future_field"] = "x"
    payload["assays"][0]["material"]["novel_property"] = 42
    experiments, metadata = parse_pazy_assay_payload(payload)
    assert len(experiments) == 1
    assert metadata["unknown_fields"]["measurement.future_field"] == 1
    assert metadata["unknown_fields"]["material.novel_property"] == 1
    # Still present in the preserved raw payload.
    assert experiments[0].raw_payload["measurement"]["future_field"] == "x"


def test_categorical_only_measurement_is_kept_as_text() -> None:
    payload = {
        "schema_version": "4.2",
        "records": [
            {
                "protein_id": 8,
                "assays": [
                    {
                        "substrate": "PET",
                        "material": {
                            "reported_name": "PET film",
                            "material_category": "polymer",
                        },
                        "conditions": {},
                        "measurements": [
                            {
                                "metric_type": "product_concentration",
                                "analyte": "TPA",
                                "value": None,
                                "unit": None,
                                "categorical_result": "positive",
                                "reported_result": "TPA detected",
                            }
                        ],
                    }
                ],
            }
        ],
    }
    experiments, _ = parse_pazy_assay_payload(payload)
    assert len(experiments) == 1
    assert experiments[0].value is None
    assert experiments[0].value_text == "TPA detected"
    assert experiments[0].endpoint == "tpa_concentration"


def test_derive_endpoint_separates_endpoints() -> None:
    assert derive_endpoint({"metric_type": "x", "analyte": "TPA"}) == "tpa_concentration"
    assert derive_endpoint({"metric_type": "x", "analyte": "MHET"}) == "mhet_concentration"
    assert (
        derive_endpoint({"metric_type": "mass_loss", "analyte": "PET mass loss"})
        == "mass_loss_percent"
    )
    ambiguous = derive_endpoint({"metric_type": "x", "analyte": "TPA and MHET"})
    assert ambiguous not in {"tpa_concentration", "mhet_concentration"}
    assert derive_endpoint({"endpoint": "legacy_name"}) == "legacy_name"
    assert derive_endpoint({"metric_type": None, "analyte": None}) is None


def test_unrecognized_payload_raises() -> None:
    with pytest.raises(ValueError, match="unrecognized PAZy assay payload"):
        parse_pazy_assay_payload({"unexpected": 1})


def test_dataset_audit_counts_polymer_eligibility() -> None:
    from enzyme_x.datasets.audit import summarize_experiments

    experiments, _ = parse_pazy_assay_payload(_load("pazy_assays.json"))
    summary = summarize_experiments(experiments)
    assert summary["total_experiments"] == 3
    assert summary["evidence_class"] == "experimental"
    # MHET-on-oligomer is present but NOT polymer-target eligible.
    assert summary["by_material_category"] == {"polymer": 2, "oligomer": 1}
    assert summary["polymer_target_eligible"]["mhet_release"] == 0
    assert summary["polymer_target_eligible"]["pet_mass_loss"] == 1
    assert summary["polymer_target_eligible"]["tpa_release"] == 1
    # Missingness is reported, never imputed.
    assert summary["condition_missingness"]["crystallinity_percent"]["missing"] == 3


def test_uniprot_accession_extracted_from_synonyms_only_when_attributed() -> None:
    from enzyme_x.datasets.importers.pazy_assays import (
        parse_pazy_assay_payload,
        uniprot_accession_from_synonyms,
    )

    # Explicit UniProt attribution -> accession harvested.
    assert (
        uniprot_accession_from_synonyms([{"name": "P12345", "source_database": "UniProtKB"}])
        == "P12345"
    )
    # Publication alias that merely looks like an accession -> NOT promoted.
    assert uniprot_accession_from_synonyms([{"name": "P12345", "source_database": None}]) is None
    assert uniprot_accession_from_synonyms([]) is None
    assert uniprot_accession_from_synonyms("P12345") is None

    # End-to-end through the parser: records carry the accession through.
    payload = _load("pazy_assays.json")
    first = payload["records"][0]
    first["synonyms"] = [
        {"name": "Q99999", "synonym_type": "accession", "source_database": "uniprot"}
    ]
    experiments, _meta = parse_pazy_assay_payload(payload)
    assert experiments
    assert all(e.protein_uniprot_accession == "Q99999" for e in experiments)
