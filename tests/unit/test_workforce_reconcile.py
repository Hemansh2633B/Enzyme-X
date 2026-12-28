"""Milestone 9: disagreements are settled by evidence, never by a vote.

Two workers can return different numbers for the same subject. The supervisor resolves that
by inspecting the records each side cites: exactly one verified side wins even if it is the
minority, several verified sides stay unresolved, and no verified side means the question
needs a measurement.
"""

from __future__ import annotations

from enzyme_x.workforce.contracts import ToolCallRecord, WorkerReport, WorkforceRun
from enzyme_x.workforce.memory import ProjectMemoryStore
from enzyme_x.workforce.reconcile import (
    EvidenceFact,
    Position,
    find_disagreements,
    resolve,
    resolve_run,
)
from enzyme_x.workforce.semantics import ConflictVerdict, WorkforceRole


def _evidence_report(name: str, measurements: list[dict]) -> WorkerReport:
    return WorkerReport(
        task_id=name,
        role=WorkforceRole.EVIDENCE,
        answer=f"{len(measurements)} measurements reviewed",
        payload={"measurements": measurements},
        tool_calls=[
            ToolCallRecord(execution_id=f"exec-{name}", tool="literature.get_claim_evidence_spans")
        ],
        produced_by=f"evidence_curator:{name}",
    )


def _measurement(
    fact_key: str, statement: str, value: float, unit: str, evidence: list[str]
) -> dict:
    return {
        "fact_key": fact_key,
        "statement": statement,
        "value": value,
        "unit": unit,
        "conditions": {"pH": 7.0},
        "evidence_ids": evidence,
        "verified": True,
    }


def test_two_positions_on_the_same_subject_are_a_disagreement() -> None:
    left = _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])])
    right = _evidence_report("t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-b"])])
    disagreements = find_disagreements([left, right])
    assert len(disagreements) == 1
    assert disagreements[0].fact_key == "kcat"
    assert set(disagreements[0].tasks) == {"t2a", "t2b"}
    assert disagreements[0].vote_count


def test_agreeing_positions_are_not_a_disagreement() -> None:
    left = _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])])
    right = _evidence_report("t2b", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-b"])])
    assert find_disagreements([left, right]) == []


def test_the_minority_wins_when_it_holds_the_verified_evidence() -> None:
    verified = _evidence_report(
        "t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])]
    )
    unverified_one = _evidence_report(
        "t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-b"])]
    )
    unverified_two = _evidence_report(
        "t2c", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-c"])]
    )
    disagreements = find_disagreements([verified, unverified_one, unverified_two])
    resolution = resolve(
        disagreements[0],
        evidence_index={
            "ev-a": EvidenceFact(evidence_id="ev-a", source="10.1000/a", verified=True),
            "ev-b": EvidenceFact(evidence_id="ev-b", source="10.1000/b", verified=False),
            "ev-c": EvidenceFact(evidence_id="ev-c", source="10.1000/c", verified=False),
        },
    )
    assert resolution.verdict is ConflictVerdict.RESOLVED
    assert resolution.winner_task == "t2a"
    assert resolution.majority_would_have_chosen is not None
    assert "worker counts were not consulted" in resolution.reason


def test_two_verified_sources_leave_the_disagreement_open() -> None:
    left = _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])])
    right = _evidence_report("t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-b"])])
    resolution = resolve(
        find_disagreements([left, right])[0],
        evidence_index={
            "ev-a": EvidenceFact(evidence_id="ev-a", verified=True),
            "ev-b": EvidenceFact(evidence_id="ev-b", verified=True),
        },
    )
    assert resolution.verdict is ConflictVerdict.UNRESOLVED
    assert resolution.winner_task is None
    assert "both positions stay visible" in resolution.reason


def test_without_verified_evidence_the_question_needs_a_measurement() -> None:
    left = _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])])
    right = _evidence_report("t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-b"])])
    resolution = resolve(
        find_disagreements([left, right])[0],
        evidence_index={
            "ev-a": EvidenceFact(evidence_id="ev-a", verified=False),
            "ev-b": EvidenceFact(evidence_id="ev-b", verified=False),
        },
    )
    assert resolution.verdict is ConflictVerdict.NEEDS_EVIDENCE
    assert resolution.evidence_checked == []


def test_superseded_evidence_does_not_resolve_a_disagreement() -> None:
    left = _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-old"])])
    right = _evidence_report("t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-new"])])
    resolution = resolve(
        find_disagreements([left, right])[0],
        evidence_index={
            "ev-old": EvidenceFact(evidence_id="ev-old", verified=True, superseded=True),
            "ev-new": EvidenceFact(evidence_id="ev-new", verified=True),
        },
    )
    assert resolution.verdict is ConflictVerdict.RESOLVED
    assert resolution.winner_task == "t2b"


def test_reviewed_memory_promotes_evidence_to_verified() -> None:
    memory = ProjectMemoryStore("reconcile-test")
    reviewed = memory.propose(
        "kcat 12.5 s-1",
        keys={"fact_key": "kcat"},
        evidence_ids=["ev-a"],
        value=12.5,
        unit="s-1",
        confidence=0.7,
        produced_by="curator:run-1",
    )
    memory.approve(reviewed.record_id, approver="dr.smith")
    left = _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])])
    right = _evidence_report("t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-z"])])
    resolution = resolve(find_disagreements([left, right])[0], memory=memory)
    assert resolution.verdict is ConflictVerdict.RESOLVED
    assert resolution.winner_task == "t2a"


def test_resolve_run_returns_disagreements_and_resolutions_together() -> None:
    run = WorkforceRun(
        run_id="wf-1",
        objective="o",
        reports=[
            _evidence_report("t2a", [_measurement("kcat", "kcat 12.5 s-1", 12.5, "s-1", ["ev-a"])]),
            _evidence_report("t2b", [_measurement("kcat", "kcat 40 s-1", 40.0, "s-1", ["ev-b"])]),
        ],
    )
    disagreements, resolutions = resolve_run(
        run,
        evidence_index={"ev-a": EvidenceFact(evidence_id="ev-a", verified=True)},
    )
    assert len(disagreements) == len(resolutions) == 1
    assert resolutions[0].winner_task == "t2a"


def test_positions_can_be_supplied_for_workers_without_measurement_payloads() -> None:
    run = WorkforceRun(run_id="wf-2", objective="o", reports=[])
    extra = [
        Position(
            task_id="t9-audit",
            role="reproducibility_auditor",
            statement="kcat: 12.5 measured",
            value=12.5,
            unit="s-1",
            evidence_ids=["ev-a"],
        ),
        Position(
            task_id="t1-literature",
            role="literature_scientist",
            statement="kcat: 40 reported",
            value=40.0,
            unit="s-1",
            evidence_ids=["ev-b"],
        ),
    ]
    disagreements, resolutions = resolve_run(
        run,
        extra_positions=extra,
        evidence_index={"ev-a": EvidenceFact(evidence_id="ev-a", verified=True)},
    )
    assert disagreements and resolutions[0].winner_task == "t9-audit"
