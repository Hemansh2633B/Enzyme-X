"""Synthetic annotation fixtures; these are not scientific gold labels."""

from __future__ import annotations

import math

import pytest

from enzyme_x.evaluation.annotation import claim_match_key, score_annotations
from enzyme_x.evaluation.metrics import wilson_interval
from enzyme_x.extraction.schemas import ExtractedClaim


def _claim(**overrides):
    claim = {
        "claim_id": "gold-1",
        "publication_id": "paper-1",
        "protein_id": "protein-1",
        "claim_type": "substrate_activity",
        "substrate": "PET",
        "endpoint": "hydrolysis_rate",
        "value": 2.0,
        "unit": "mg/L",
        "conditions": {"temperature_c": 30},
    }
    claim.update(overrides)
    return claim


def test_perfect_synthetic_match_has_wilson_intervals() -> None:
    predicted = _claim(claim_id="predicted-1")
    result = score_annotations([predicted], [_claim()])
    assert result["counts"] == {
        "true_positive": 1,
        "false_positive": 0,
        "false_negative": 0,
        "predicted": 1,
        "gold": 1,
    }
    assert result["precision"]["value"] == 1.0
    assert result["recall"]["value"] == 1.0
    assert result["f1"]["value"] == 1.0
    assert result["precision"]["low"] == pytest.approx(wilson_interval(1, 1)[0])
    assert result["unit_accuracy"]["value"] == 1.0
    assert result["value_accuracy"]["value"] == 1.0
    assert result["metadata"]["gold_labels_created"] is False


def test_wrong_unit_and_value_are_separate_from_claim_match() -> None:
    result = score_annotations([_claim(claim_id="predicted-1", value=3.0, unit="g/L")], [_claim()])
    assert result["counts"]["true_positive"] == 1
    assert result["precision"]["value"] == 1.0
    assert result["unit_accuracy"]["value"] == 0.0
    assert result["value_accuracy"]["value"] == 0.0
    assert result["matches"][0]["unit_match"] is False
    assert result["matches"][0]["value_match"] is False


def test_unmatched_claims_and_missing_accuracy_fields_are_not_zeroed() -> None:
    result = score_annotations(
        [_claim(claim_id="extra", substrate="PLA")],
        [_claim(value=None, unit=None), _claim(claim_id="gold-2", substrate="PEF")],
    )
    assert result["counts"]["true_positive"] == 0
    assert result["counts"]["false_positive"] == 1
    assert result["counts"]["false_negative"] == 2
    assert result["precision"]["value"] == 0.0
    assert result["recall"]["value"] == 0.0
    assert result["f1"]["value"] == 0.0
    assert result["unit_accuracy"]["value"] is None
    assert result["value_accuracy"]["value"] is None
    assert result["unit_accuracy"]["n"] == 0
    assert result["unit_accuracy"]["low"] == 0.0
    assert result["unit_accuracy"]["high"] == 1.0


def test_missing_predicted_value_is_incorrect_not_skipped() -> None:
    result = score_annotations([_claim(value=None)], [_claim()])
    assert result["value_accuracy"]["n"] == 1
    assert result["value_accuracy"]["successes"] == 0
    assert result["value_accuracy"]["value"] == 0.0
    assert result["matches"][0]["value_match"] is False


def test_repeated_claims_match_one_to_one_and_ids_break_ties() -> None:
    gold = [
        _claim(claim_id="gold-a", value=1.0),
        _claim(claim_id="gold-b", value=2.0),
    ]
    predicted = [
        _claim(claim_id="gold-b", value=2.0),
        _claim(claim_id="gold-a", value=1.0),
    ]
    result = score_annotations(predicted, gold)
    assert result["counts"]["true_positive"] == 2
    assert result["counts"]["false_positive"] == 0
    assert result["value_accuracy"]["value"] == 1.0
    assert [match["gold_claim_id"] for match in result["matches"]] == ["gold-b", "gold-a"]


def test_existing_extracted_claim_content_is_supported() -> None:
    predicted = ExtractedClaim(
        publication_doi="paper-1",
        protein_source_id="protein-1",
        substrate="PET",
        content={
            "endpoint": "hydrolysis_rate",
            "value": 2.0,
            "unit": "mg/L",
            "conditions": {"temperature_c": 30},
        },
    )
    result = score_annotations([predicted], [_claim()])
    assert result["counts"]["true_positive"] == 1
    assert result["unit_accuracy"]["value"] == 1.0
    assert result["value_accuracy"]["value"] == 1.0


def test_explicit_key_and_tolerances_are_explicit() -> None:
    gold = _claim(match_key="measurement-a", value=10.0)
    predicted = _claim(match_key="measurement-a", value=10.1)
    assert claim_match_key(gold) == claim_match_key(predicted)
    exact = score_annotations([predicted], [gold])
    tolerant = score_annotations([predicted], [gold], value_tolerance=0.2)
    assert exact["value_accuracy"]["value"] == 0.0
    assert tolerant["value_accuracy"]["value"] == 1.0
    with pytest.raises(ValueError, match="non-negative"):
        score_annotations([], [], value_tolerance=-1)
    assert math.isfinite(tolerant["f1"]["low"])
