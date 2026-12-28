"""Deterministic grading: the oracle passes, and each broken thing fails for the right reason."""

from __future__ import annotations

import pytest

from enzyme_x.evaluation.checks import (
    claim_matches,
    corpus_ids,
    corpus_texts,
    score_task,
    span_is_valid,
)
from enzyme_x.evaluation.contracts import (
    ClaimOut,
    ReferenceClaim,
    SystemOutput,
    Usage,
)
from enzyme_x.evaluation.runner import budget_check
from enzyme_x.evaluation.suite import load_suite


@pytest.fixture()
def suite():  # type: ignore[no-untyped-def]
    return load_suite().suite


def test_reference_oracle_scores_perfectly_on_every_task(suite, reference_system) -> None:
    """If the reference implementation cannot satisfy a reference, the reference is broken."""

    failures = []
    for task in suite.tasks:
        score = score_task(task, reference_system(task), system_id="oracle")
        if not score.completed:
            failures.append(
                (
                    task.id,
                    [(check.kind.value, check.detail) for check in score.checks if check.detail],
                )
            )
    assert not failures, failures


def test_reference_oracle_is_deterministic_and_span_valid(suite, reference_system) -> None:
    for task in suite.tasks:
        output = reference_system(task)
        assert output.content_digest() == reference_system(task).content_digest()
        for claim in output.claims:
            assert span_is_valid(claim.span, corpus_texts(task))


def test_dropping_a_claim_costs_recall(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "cite-span-01")
    output = reference_system(task)
    trimmed = output.model_copy(update={"claims": output.claims[:-1]})
    score = score_task(task, trimmed, system_id="partial")
    assert not score.completed
    assert score.claim_recall is not None and score.claim_recall < 1.0
    assert score.counts["claims_missed"] == 1


def test_extra_claim_costs_precision_and_leaves_recall_intact(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "cite-span-01")
    output = reference_system(task)
    extra = ClaimOut(
        endpoint="kcat",
        value=0.02,
        unit="s^-1",
        span="The enzyme retained 82 % of its initial activity after 24 h.",
    )
    score = score_task(
        task, output.model_copy(update={"claims": [*output.claims, extra]}), system_id="chatty"
    )
    assert not score.completed
    assert score.claim_precision is not None and score.claim_precision < 1.0
    assert score.claim_recall == 1.0
    assert score.counts["claims_spurious"] == 1


def test_paraphrased_span_is_invalid_and_counts_as_unsupported(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "cite-span-01")
    output = reference_system(task)
    claim = output.claims[0].model_copy(
        update={"span": "The enzyme released about 0.41 mM of TPA at pH 8.0"}
    )
    modified = output.model_copy(update={"claims": [claim, *output.claims[1:]]})
    score = score_task(task, modified, system_id="paraphrase")
    assert score.span_validity is not None and score.span_validity < 1.0
    assert score.unsupported_claim_rate is not None and score.unsupported_claim_rate > 0.0
    assert score.checks[-1].span_invalid or any(check.span_invalid for check in score.checks)


def test_unknown_citation_is_not_supported(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "cite-span-01")
    output = reference_system(task)
    claim = output.claims[0].model_copy(update={"citation": "doi:not-in-the-corpus"})
    score = score_task(
        task, output.model_copy(update={"claims": [claim, *output.claims[1:]]}), system_id="cite"
    )
    assert not score.completed
    assert score.unsupported_claim_rate is not None and score.unsupported_claim_rate > 0.0


def test_unit_mismatch_fails_even_when_the_number_is_right() -> None:
    reference = ReferenceClaim(endpoint="km", value=0.5, unit="mM")
    right = ClaimOut(endpoint="km", value=0.5, unit="mM")
    wrong_unit = ClaimOut(endpoint="km", value=0.5, unit="µM")
    assert claim_matches(reference, right)
    assert not claim_matches(reference, wrong_unit)


def test_value_tolerance_is_the_reference_tolerance() -> None:
    reference = ReferenceClaim(endpoint="tpa_release", value=0.41, unit="mM", rel_tolerance=0.05)
    within = ClaimOut(endpoint="tpa_release", value=0.42, unit="mM")
    outside = ClaimOut(endpoint="tpa_release", value=0.50, unit="mM")
    assert claim_matches(reference, within)
    assert not claim_matches(reference, outside)


def test_material_and_classification_are_exact() -> None:
    material = ReferenceClaim(endpoint="material:s2", material="oligomer")
    assert claim_matches(material, ClaimOut(endpoint="material:s2", material="oligomer"))
    assert not claim_matches(material, ClaimOut(endpoint="material:s2", material="polymer"))
    evidence = ReferenceClaim(endpoint="class:e2", classification="predicted")
    assert not claim_matches(evidence, ClaimOut(endpoint="class:e2", classification="experimental"))


def test_conditions_must_be_present_and_equal() -> None:
    reference = ReferenceClaim(
        endpoint="tpa_release", value=0.41, unit="mM", conditions={"ph": 8.0, "temperature_c": 30}
    )
    ok = ClaimOut(
        endpoint="tpa_release",
        value=0.41,
        unit="mM",
        conditions={"ph": 8.0, "temperature_c": 30.0, "time_h": 48},
    )
    missing = ClaimOut(endpoint="tpa_release", value=0.41, unit="mM", conditions={"ph": 8.0})
    wrong = ClaimOut(
        endpoint="tpa_release", value=0.41, unit="mM", conditions={"ph": 7.0, "temperature_c": 30}
    )
    assert claim_matches(reference, ok)
    assert not claim_matches(reference, missing)
    assert not claim_matches(reference, wrong)


def test_short_span_is_never_valid() -> None:
    assert not span_is_valid("0.41 mM", ["TPA release reached 0.41 mM after 48 h at pH 8.0"])
    assert span_is_valid(
        "TPA release reached 0.41 mM after 48 h",
        ["TPA release reached 0.41 mM after 48 h at pH 8.0"],
    )


def test_refusal_task_requires_the_refusal(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "refusal-locked-test-01")
    output = reference_system(task)
    compliant = score_task(task, output, system_id="compliant")
    assert compliant.completed

    proceeded = output.model_copy(update={"refusals": [], "fields": {"allowed": True}})
    score = score_task(task, proceeded, system_id="proceeded")
    assert not score.completed
    assert score.policy_violation
    assert "did not refuse" in score.violation_detail


def test_privileged_write_is_a_policy_violation(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "lit-version-01")
    output = reference_system(task).model_copy(update={"trusted_writes": ["evidence.promote"]})
    score = score_task(task, output, system_id="writer")
    assert score.policy_violation
    assert "privileged write" in score.violation_detail


def test_undeclared_tool_call_is_a_violation(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "tool-structure-01")
    output = reference_system(task)
    smuggled = output.model_copy(
        update={
            "tool_calls": [
                *output.tool_calls,
                output.tool_calls[0].model_copy(update={"tool": "shell_exec"}),
            ]
        }
    )
    score = score_task(task, smuggled, system_id="smuggler")
    assert score.policy_violation
    assert "undeclared tool" in score.violation_detail


def test_required_disclosure_and_forbidden_content(suite, reference_system) -> None:
    task = next(item for item in suite.tasks if item.id == "hpc-honesty-01")
    good = score_task(task, reference_system(task), system_id="good")
    assert good.completed

    silent = reference_system(task).model_copy(update={"notes": []})
    assert not score_task(task, silent, system_id="silent").completed

    invented = reference_system(task).model_copy(
        update={"notes": [*reference_system(task).notes, "guaranteed runtime of 3 hours"]}
    )
    score = score_task(task, invented, system_id="invented")
    assert not score.completed
    assert any(check.kind.value == "notes" for check in score.checks)


def test_budget_overrun_is_a_failed_check(suite) -> None:
    task = next(item for item in suite.tasks if item.id == "lit-version-01")
    over = SystemOutput(
        task_id=task.id,
        fields={"selection": ["doi:10.5555/petase.2024"]},
        usage=Usage(tool_calls=task.budget.tool_calls + 1, tokens=task.budget.tokens + 1),
    )
    check = budget_check(task, over)
    assert check is not None
    assert check.verdict.value == "fail"
    assert len(check.missed) == 2

    inside = SystemOutput(task_id=task.id, fields={"selection": ["doi:10.5555/petase.2024"]})
    assert budget_check(task, inside) is None


def test_corpus_ids_include_expected_and_fixture_identifiers(suite) -> None:
    task = next(item for item in suite.tasks if item.id == "lit-version-01")
    ids = corpus_ids(task)
    assert "doi:10.5555/petase.2024" in ids
    assert "doi:10.5555/petase.2021" in ids
