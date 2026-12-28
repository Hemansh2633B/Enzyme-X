"""Milestone 9: isolated, budgeted context windows.

A worker sees a curated slice of memory and the evidence its task may use, and nothing else.
When the window cannot hold the required evidence and the caveats that make it meaningful,
the builder refuses instead of quietly dropping them, because a number without its condition
is a different claim.
"""

from __future__ import annotations

import pytest

from enzyme_x.workforce.context import build_context
from enzyme_x.workforce.contracts import WorkerBrief
from enzyme_x.workforce.memory import (
    ProjectMemoryStore,
    RunContextStore,
    TranscriptEntry,
)
from enzyme_x.workforce.semantics import InsufficientContextError, WorkforceRole


def _brief(**overrides: object) -> WorkerBrief:
    base: dict[str, object] = {
        "task_id": "t2-evidence",
        "role": WorkforceRole.EVIDENCE,
        "objective": "assess PETase variants",
        "question": "which measurements support the objective?",
        "output_schema": "EvidenceReviewPayload",
        "allowed_tools": ["literature.get_claim_evidence_spans"],
        "context_keys": {"protein": "P12345"},
        "max_tool_calls": 4,
        "context_budget_bytes": 4000,
        "idempotency_key": "idem-test",
    }
    base.update(overrides)
    return WorkerBrief.model_validate(base)


def _memory() -> ProjectMemoryStore:
    store = ProjectMemoryStore("context-test")
    review = store.propose(
        "kcat 12.5 s-1 at pH 7.0, 30 C",
        keys={"fact_key": "kcat", "protein": "P12345"},
        evidence_ids=["ev-measured"],
        value=12.5,
        unit="s-1",
        confidence=0.7,
        limitations=["single buffer condition"],
        produced_by="curator:run-1",
    )
    store.approve(review.record_id, approver="dr.smith")
    stale = store.propose(
        "kcat 40 s-1 (old assay)",
        keys={"fact_key": "kcat", "protein": "P12345"},
        evidence_ids=["ev-old"],
        value=40.0,
        unit="s-1",
        confidence=0.4,
    )
    store.approve(stale.record_id, approver="dr.smith")
    return store


def test_missing_required_evidence_is_a_refusal_not_a_summary() -> None:
    brief = _brief(inputs={"required_evidence": ["ev-does-not-exist"]})
    with pytest.raises(InsufficientContextError):
        build_context(WorkforceRole.EVIDENCE, brief, memory=_memory(), available_evidence={"ev-x"})


def test_context_carries_the_evidence_the_task_declared() -> None:
    brief = _brief(inputs={"required_evidence": ["ev-measured"]})
    context = build_context(
        WorkforceRole.EVIDENCE,
        brief,
        memory=_memory(),
        available_evidence={"ev-measured"},
    )
    assert context.required_evidence == ["ev-measured"]
    assert "ev-measured" in context.evidence_ids
    assert any(item.status == "reviewed" for item in context.memory)
    assert "single buffer condition" in context.caveats
    assert context.bytes_used <= context.budget_bytes


def test_context_retrieves_by_key_and_ignores_other_subjects() -> None:
    store = _memory()
    other = store.propose(
        "km 2 mM", keys={"fact_key": "km", "protein": "Q99999"}, evidence_ids=["ev-km"]
    )
    store.approve(other.record_id, approver="dr.smith")
    context = build_context(WorkforceRole.EVIDENCE, _brief(), memory=store)
    statements = [item.statement for item in context.memory]
    assert not any("km 2 mM" in statement for statement in statements)
    assert any("kcat" in statement for statement in statements)


def test_a_superseded_record_is_visible_but_marked_stale() -> None:
    store = _memory()
    current = [
        record for record in store.search({"fact_key": "kcat"}) if record.status.value == "reviewed"
    ][0]
    old = [
        record
        for record in store.search({"fact_key": "kcat"})
        if record.record_id != current.record_id
    ][0]
    replacement = store.propose(
        "kcat 14.1 s-1 at pH 7.4",
        keys={"fact_key": "kcat", "protein": "P12345"},
        evidence_ids=["ev-new"],
        value=14.1,
        unit="s-1",
        confidence=0.75,
        produced_by="curator:run-2",
    )
    store.approve(replacement.record_id, approver="dr.jones")
    store.supersede(old.record_id, replacement.record_id, actor="dr.jones", reason="better assay")
    context = build_context(WorkforceRole.EVIDENCE, _brief(), memory=store)
    flagged = {item.record_id: item.stale for item in context.memory}
    assert flagged.get(old.record_id) is True
    assert flagged.get(replacement.record_id) is False


def test_a_budget_too_small_for_the_caveats_is_refused() -> None:
    brief = _brief(context_budget_bytes=1000, inputs={"required_evidence": ["ev-long"]})
    with pytest.raises(InsufficientContextError):
        build_context(
            WorkforceRole.EVIDENCE,
            brief,
            memory=_memory(),
            available_evidence={"ev-long"},
            extra_caveats=["c" * 2000],
        )


def test_a_tight_budget_drops_memory_but_says_so() -> None:
    store = _memory()
    brief = _brief(context_budget_bytes=1200)
    context = build_context(WorkforceRole.EVIDENCE, brief, memory=store)
    if context.dropped_memory:
        assert any("left out" in item for item in context.limitations)
        assert context.bytes_used <= context.budget_bytes


def test_the_transcript_is_bounded_and_marked_when_truncated() -> None:
    run_context = RunContextStore()
    run_context.start("run-ctx")
    for index in range(20):
        run_context.append(
            "run-ctx",
            TranscriptEntry(
                kind="tool",
                actor="literature_scientist",
                text=f"observation {index} " + "y" * 200,
                evidence_ids=[f"ev-{index}"],
            ),
        )
    brief = _brief(task_id="run-ctx--evidence", context_budget_bytes=2500)
    context = build_context(
        WorkforceRole.EVIDENCE, brief, memory=_memory(), run_context=run_context
    )
    assert context.bytes_used <= context.budget_bytes
    if "truncated" in context.transcript:
        assert any("truncated" in item for item in context.limitations)


def test_the_prompt_payload_is_ids_and_bounded_text_only() -> None:
    context = build_context(WorkforceRole.EVIDENCE, _brief(), memory=_memory())
    payload = context.prompt_payload()
    assert payload["task_id"] == "t2-evidence"
    assert payload["role"] == "evidence_curator"
    assert isinstance(payload["memory"], list)
    assert "evidence_ids" in payload
    for excerpt in payload["memory"]:
        assert isinstance(excerpt["record_id"], str)
        assert isinstance(excerpt["evidence_ids"], list)
