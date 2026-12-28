"""Milestone 9: memory provenance, review, supersession and retention.

The tests in this file are the memory policy, executable. A fact without evidence or a run
is refused; a proposal is not reviewed knowledge; the producer may not approve its own
record; a low-confidence model summary cannot be promoted even by a human who wants to; a
superseded record keeps its validity window and stays visible in the contradiction list; and
deletion is off unless an operator turned it on.
"""

from __future__ import annotations

import pytest

from enzyme_x.workforce.memory import (
    MemoryKeys,
    MemoryRecord,
    Playbook,
    ProjectMemoryStore,
    RetentionPolicy,
    RunContextStore,
    SkillsLibrary,
    TranscriptEntry,
)
from enzyme_x.workforce.semantics import (
    InsufficientContextError,
    MemoryConfidenceError,
    MemoryStatus,
    PlaybookError,
    RetentionDeniedError,
    SelfApprovalError,
    UnknownMemoryError,
    UnknownPlaybookError,
    UnprovenancedMemoryError,
)


def _store(**kwargs: object) -> ProjectMemoryStore:
    return ProjectMemoryStore("test-project", **kwargs)  # type: ignore[arg-type]


def test_a_fact_without_evidence_or_a_run_is_refused() -> None:
    store = _store()
    with pytest.raises(UnprovenancedMemoryError):
        store.propose("kcat is about 12 s-1", keys={"fact_key": "kcat"})


def test_a_proposal_is_not_reviewed_knowledge_until_a_human_approves_it() -> None:
    store = _store()
    record = store.propose(
        "kcat 12.5 s-1 at pH 7.0",
        keys={"fact_key": "kcat", "protein": "P12345"},
        evidence_ids=["ev-1"],
        value=12.5,
        unit="s-1",
        confidence=0.62,
        produced_by="evidence_curator:run-1",
    )
    assert record.status is MemoryStatus.PROPOSED
    assert store.search({"fact_key": "kcat"})[0].status is MemoryStatus.PROPOSED

    approved = store.approve(record.record_id, approver="dr.smith", note="checked the assay")
    assert approved.status is MemoryStatus.REVIEWED
    assert approved.approved_by == "dr.smith"
    assert approved.produced_by == "evidence_curator:run-1"


def test_a_producer_may_not_approve_its_own_record() -> None:
    store = _store()
    record = store.propose(
        "variant is 2x more active",
        keys={"fact_key": "fold_change"},
        evidence_ids=["ev-2"],
        produced_by="evidence_curator:run-7",
    )
    with pytest.raises(SelfApprovalError):
        store.approve(record.record_id, approver="evidence_curator:run-7")
    with pytest.raises(SelfApprovalError):
        store.reject(record.record_id, actor="evidence_curator:run-7", reason="no")


def test_a_low_confidence_model_summary_cannot_be_promoted() -> None:
    store = _store()
    record = store.propose(
        "the model suggests the variant is more thermostable",
        keys={"fact_key": "thermostability"},
        evidence_ids=["ev-pred-1"],
        confidence=0.2,
        confidence_source="model",
        produced_by="ml_scientist:t5",
    )
    with pytest.raises(MemoryConfidenceError):
        store.approve(record.record_id, approver="dr.smith")
    assert store.get(record.record_id).status is MemoryStatus.PROPOSED


def test_supersession_keeps_the_old_record_visible_with_its_window() -> None:
    store = _store()
    old = store.propose(
        "kcat 12.5 s-1",
        keys={"fact_key": "kcat", "protein": "P12345"},
        evidence_ids=["ev-old"],
        value=12.5,
        unit="s-1",
        confidence=0.6,
        produced_by="curator:run-1",
    )
    store.approve(old.record_id, approver="dr.smith")
    new = store.propose(
        "kcat 14.1 s-1 under the same conditions",
        keys={"fact_key": "kcat", "protein": "P12345"},
        evidence_ids=["ev-new"],
        value=14.1,
        unit="s-1",
        confidence=0.7,
        produced_by="curator:run-2",
    )
    store.approve(new.record_id, approver="dr.jones")
    superseded, replacement = store.supersede(
        old.record_id, new.record_id, actor="dr.jones", reason="better assay"
    )
    assert superseded.status is MemoryStatus.SUPERSEDED
    assert superseded.superseded_by == replacement.record_id
    assert superseded.valid_until is not None
    assert replacement.supersedes == old.record_id
    # The old fact is still retrievable: history is not erased by a newer answer.
    assert {item.record_id for item in store.search({"protein": "P12345"})} == {
        old.record_id,
        new.record_id,
    }
    assert [item.record_id for item in store.current("kcat")] == [new.record_id]
    assert store.contradictions() == [], "one live position is not a contradiction"


def test_contradictory_positions_stay_visible_until_one_is_superseded() -> None:
    store = _store()
    first = store.propose(
        "kcat 12.5 s-1",
        keys={"fact_key": "kcat"},
        evidence_ids=["ev-a"],
        value=12.5,
        unit="s-1",
    )
    second = store.propose(
        "kcat 40 s-1",
        keys={"fact_key": "kcat"},
        evidence_ids=["ev-b"],
        value=40.0,
        unit="s-1",
    )
    groups = store.contradictions()
    assert len(groups) == 1
    assert set(groups[0].record_ids) == {first.record_id, second.record_id}
    assert len(groups[0].positions) == 2
    store.approve(second.record_id, approver="dr.smith")
    assert store.contradictions()[0].live


def test_supersession_requires_a_reviewed_replacement_with_the_same_subject() -> None:
    store = _store()
    old = store.propose(
        "kcat 12.5", keys={"fact_key": "kcat"}, evidence_ids=["ev-a"], value=12.5, unit="s-1"
    )
    store.approve(old.record_id, approver="dr.smith")
    draft = store.propose(
        "kcat 13", keys={"fact_key": "kcat"}, evidence_ids=["ev-b"], value=13.0, unit="s-1"
    )
    with pytest.raises(Exception):
        store.supersede(old.record_id, draft.record_id, actor="dr.smith")
    other = store.propose(
        "km 2 mM",
        keys={"fact_key": "km"},
        evidence_ids=["ev-c"],
        value=2.0,
        unit="mM",
        produced_by="x",
    )
    store.approve(other.record_id, approver="dr.jones")
    with pytest.raises(Exception):
        store.supersede(old.record_id, other.record_id, actor="dr.jones")


def test_deletion_is_refused_unless_the_operator_allows_it() -> None:
    store = _store()
    record = store.propose("kcat 12.5", keys={"fact_key": "kcat"}, evidence_ids=["ev-a"])
    with pytest.raises(RetentionDeniedError):
        store.delete(record.record_id, actor="dr.smith", reason="cleanup")
    permissive = _store(policy=RetentionPolicy(allow_delete=True, require_reason=True))
    kept = permissive.propose("kcat 12.5", keys={"fact_key": "kcat"}, evidence_ids=["ev-a"])
    with pytest.raises(RetentionDeniedError):
        permissive.delete(kept.record_id, actor="dr.smith")
    permissive.delete(kept.record_id, actor="dr.smith", reason="operator policy: 30 days")
    with pytest.raises(UnknownMemoryError):
        permissive.get(kept.record_id)


def test_retention_window_prunes_only_superseded_records() -> None:
    store = _store(policy=RetentionPolicy(retention_days=30, allow_delete=False))
    record = store.propose(
        "old kcat 12.5", keys={"fact_key": "kcat"}, evidence_ids=["ev-a"], value=12.5, unit="s-1"
    )
    store.approve(record.record_id, approver="dr.smith")
    store._records()[0].status = MemoryStatus.SUPERSEDED
    store._records()[0].valid_until = "2020-01-01T00:00:00+00:00"
    store._save(store._records())
    assert store.prune_expired() == 1


def test_memory_persists_across_store_instances(tmp_path) -> None:
    root = tmp_path / "memory"
    first = ProjectMemoryStore("persisted", root=root)
    record = first.propose(
        "kcat 12.5", keys={"fact_key": "kcat"}, evidence_ids=["ev-a"], value=12.5, unit="s-1"
    )
    second = ProjectMemoryStore("persisted", root=root)
    assert second.get(record.record_id).record_id == record.record_id
    assert second.search({"fact_key": "kcat"})


def test_retrieval_by_key_covers_protein_publication_and_endpoint() -> None:
    store = _store()
    store.propose(
        "structurally related to hydrolase fold",
        keys={"protein": "P12345", "publication": "10.1000/abc", "endpoint": "kcat"},
        evidence_ids=["ev-a"],
    )
    assert store.search({"protein": "P12345"})
    assert store.search({"publication": "10.1000/abc"})
    assert store.search({"endpoint": "kcat"})
    assert store.search({"endpoint": "km"}) == []


def test_run_context_offload_preserves_evidence_ids_and_caveats() -> None:
    store = RunContextStore()
    store.start("run-1", "objective")
    for index in range(12):
        store.append(
            "run-1",
            TranscriptEntry(
                kind="tool",
                actor="literature_scientist",
                text=f"call {index} " + "x" * 50,
                evidence_ids=[f"ev-{index}"],
                caveats=[f"caveat-{index}"],
            ),
        )
    summary = store.offload("run-1", keep_entries=3)
    assert summary.dropped_entries == 9
    assert set(summary.evidence_ids) == {f"ev-{index}" for index in range(9)}
    assert {f"caveat-{index}" for index in range(12)} <= set(summary.caveats)
    assert len(store.load("run-1").entries) == 3


def test_a_budget_that_cannot_hold_mandatory_ids_is_refused() -> None:
    store = RunContextStore()
    store.start("run-2")
    store.append("run-2", TranscriptEntry(text="short note"))
    with pytest.raises(InsufficientContextError):
        store.require_budget("run-2", max_bytes=10, must_keep=["ev-" + "x" * 50])


def test_playbooks_need_a_version_and_a_test() -> None:
    library = SkillsLibrary()
    with pytest.raises(Exception):
        Playbook(name="lit-map", version="latest", role="literature_scientist", steps=["search"])
    playbook = Playbook(
        name="lit-map",
        version="1.0.0",
        role="literature_scientist",
        steps=["search", "extract", "cite"],
        tests=["tests/unit/test_workforce_memory.py::test_playbooks_need_a_version_and_a_test"],
    )
    library.register(playbook)
    assert library.load("literature_scientist", "lit-map").version == "1.0.0"
    with pytest.raises(UnknownPlaybookError):
        library.load("literature_scientist", "lit-map", "9.9.9")
    conflicting = playbook.model_copy(update={"steps": ["something else"]})
    with pytest.raises(PlaybookError):
        library.register(conflicting)


def test_a_playbook_without_tests_is_refused_by_the_library() -> None:
    library = SkillsLibrary()
    with pytest.raises(PlaybookError):
        library.register(
            Playbook.model_construct(
                name="untested",
                version="1.0.0",
                role="ml_scientist",
                steps=["do something"],
                tests=[],
            )
        )


def test_memory_record_view_exposes_trust_and_validity() -> None:
    record = MemoryRecord(
        record_id="mem-1",
        statement="kcat 12.5 s-1",
        keys=MemoryKeys(fact_key="kcat"),
        evidence_ids=["ev-a"],
        confidence=0.6,
        produced_by="curator:run-1",
    )
    view = record.view()
    assert view.status is MemoryStatus.PROPOSED
    assert view.keys == {"fact_key": "kcat"}
    assert view.valid_from
