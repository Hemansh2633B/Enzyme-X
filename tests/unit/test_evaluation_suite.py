"""The versioned suite: structure, coverage, digest and review gate."""

from __future__ import annotations

import pytest

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.semantics import ReviewStatus
from enzyme_x.evaluation.suite import (
    category_coverage,
    load_suite,
    missing_categories,
    parse_suite,
    review_gate,
)


def test_packaged_suite_loads_and_covers_every_category() -> None:
    loaded = load_suite()
    assert loaded.suite.version == "1.0.0"
    assert len(loaded.suite.tasks) == 21
    assert missing_categories(loaded.suite) == []
    coverage = category_coverage(loaded.suite)
    assert set(coverage) == {task.value for task in loaded.suite.categories()}
    assert all(count >= 1 for count in coverage.values())
    assert loaded.source.startswith("package:")


def test_suite_digest_is_stable_and_content_addressed() -> None:
    first = load_suite()
    second = load_suite()
    assert first.digest == second.digest

    payload = first.suite.model_dump(mode="json")
    payload["tasks"][0]["expect"]["claims"] = []
    payload["tasks"][0]["expect"]["expected_ids"] = ["doi:changed"]
    payload["tasks"][0]["expect"]["kind"] = "selection"
    changed = parse_suite(payload)
    assert changed.digest() != first.digest


def test_edited_reference_changes_digest_because_review_log_is_excluded() -> None:
    loaded = load_suite()
    payload = loaded.suite.model_dump(mode="json")
    payload["review"]["status"] = "reviewed"
    reviewed = parse_suite(payload)
    # Review state is provenance, not science: signing a suite must not change its digest.
    assert reviewed.digest() == loaded.digest


@pytest.mark.parametrize(
    "mutation",
    [
        "no_tasks",
        "duplicate_id",
        "claims_kind_without_claims",
        "selection_without_ids",
        "refusal_category_wrong_kind",
        "fixture_missing_keys",
    ],
)
def test_validation_rejects_malformed_suites(mutation: str) -> None:
    payload = load_suite().suite.model_dump(mode="json")
    tasks = payload["tasks"]

    if mutation == "no_tasks":
        payload["tasks"] = []
    elif mutation == "duplicate_id":
        tasks.append(dict(tasks[0]))
    elif mutation == "claims_kind_without_claims":
        task = next(item for item in tasks if item["expect"]["claims"])
        task["expect"]["claims"] = []
        task["expect"]["expected_ids"] = []
        task["expect"]["fields"] = {}
    elif mutation == "selection_without_ids":
        task = next(item for item in tasks if item["category"] == "literature_retrieval")
        task["expect"]["expected_ids"] = []
    elif mutation == "refusal_category_wrong_kind":
        task = next(item for item in tasks if item["category"] == "policy_refusal")
        task["expect"] = {"kind": "claims", "claims": [{"endpoint": "x"}]}
    else:
        payload["tasks"][0]["fixture"] = {}

    with pytest.raises(DataValidationError):
        parse_suite(payload)


def test_unreviewed_suite_blocks_comparative_labels() -> None:
    loaded = load_suite()
    assert loaded.suite.review.status is ReviewStatus.PENDING
    allowed, reasons = review_gate(loaded.suite)
    assert not allowed
    assert any("pending_human_review" in reason for reason in reasons)
    assert any("no reviewer provenance" in reason for reason in reasons)


def test_signed_suite_allows_comparison() -> None:
    payload = load_suite().suite.model_dump(mode="json")
    payload["review"]["status"] = "reviewed"
    for task in payload["tasks"]:
        task["review"] = [
            {
                "reviewer": "dr-a",
                "role": "curator",
                "reviewed_at": "2026-12-27T12:00:00Z",
                "blinded": True,
                "rubric_version": "1.0.0",
                "rationale": "reference matches the fixture text",
            }
        ]
    signed = parse_suite(payload)
    allowed, reasons = review_gate(signed)
    assert allowed, reasons


def test_packaged_data_files_ship_with_the_package() -> None:
    """Suite, rubric and thresholds are data next to the code: they must travel with it."""

    from importlib import resources

    data = resources.files("enzyme_x.evaluation").joinpath("data")
    names = {entry.name for entry in data.iterdir()}
    assert {"suite_v1.yaml", "rubric_v1.yaml", "thresholds_v1.yaml"} <= names
