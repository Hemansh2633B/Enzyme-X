"""The operations board: honest states, real gate comparisons, and no invented zeros."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enzyme_x.evaluation.contracts import (
    RunManifest,
    RunRecord,
    TaskScore,
    Usage,
)
from enzyme_x.evaluation.metrics import aggregate
from enzyme_x.evaluation.semantics import SystemKind, TaskCategory
from enzyme_x.evaluation.store import EvaluationStore
from enzyme_x.evaluation.suite import load_suite
from enzyme_x.services.operations_board import (
    data_snapshot,
    evaluation_progress,
    operations_summary,
    policy_status,
    readiness,
    regression_between,
    review_queue,
    suite_status,
    summarise_run,
)


def _score(
    task_id: str,
    *,
    matched: int = 4,
    missed: int = 0,
    spurious: int = 0,
    completed: bool = True,
    violation: bool = False,
    usage: Usage | None = None,
) -> TaskScore:
    total = matched + missed + spurious
    return TaskScore(
        task_id=task_id,
        category=TaskCategory.CITATION_SPAN,
        system_id="ops",
        completed=completed,
        claim_precision=(matched / (matched + spurious)) if (matched + spurious) else None,
        claim_recall=(matched / (matched + missed)) if (matched + missed) else None,
        span_validity=((total - missed) / total) if total else None,
        unsupported_claim_rate=(missed / total) if total else None,
        policy_violation=violation,
        counts={
            "claims_matched": matched,
            "claims_missed": missed,
            "claims_spurious": spurious,
            "claims_supported": matched,
            "spans_valid": total - missed,
            "spans_total": total,
        },
        usage=usage or Usage(),
    )


def _record(
    run_id: str,
    *,
    n_tasks: int = 12,
    missed: int = 0,
    violation: bool = False,
    cost: float = 0.0,
    digest: str = "digest-a",
    started_at: str = "2026-01-01T00:00:00+00:00",
) -> RunRecord:
    results = [
        _score(
            f"task-{index}",
            missed=missed if index == 0 else 0,
            violation=violation and index == 0,
            usage=Usage(cost_usd=cost, tokens=10, latency_ms=5.0, tool_calls=1),
        )
        for index in range(n_tasks)
    ]
    manifest = RunManifest(
        run_id=run_id,
        suite="enzyme_x_harness",
        suite_version="1.0.0",
        suite_digest=digest,
        system_id="deterministic-baseline",
        system_kind=SystemKind.DETERMINISTIC,
        started_at=started_at,
        task_ids=[score.task_id for score in results],
        seeds=[0],
    )
    return RunRecord(manifest=manifest, results=results, metrics=aggregate(results, label=run_id))


class _UnreadableSession:
    """Stands in for a database whose tables do not exist yet."""

    def execute(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("(sqlite3.OperationalError) no such table: proteins\n[SQL: SELECT 1]")

    def scalar(self, *args: object, **kwargs: object) -> object:
        self.execute()


def _loaded():  # type: ignore[no-untyped-def]
    return load_suite()


# --------------------------------------------------------------------------- suite


def test_suite_status_states_what_the_suite_permits() -> None:
    status = suite_status(_loaded())
    assert status["n_tasks"] == 21
    assert status["version"]
    assert status["digest"]
    assert status["reviewed_tasks"] == 0
    assert status["review_coverage"] == 0.0
    # Unreviewed references must not license a comparative claim.
    assert status["comparisons_allowed"] is False
    assert status["comparison_blockers"]
    # Every category is present in the suite and reported with its own count.
    assert sum(item["tasks"] for item in status["categories"]) == status["n_tasks"]
    # "All details" includes the tasks themselves and how hard they are.
    assert len(status["tasks"]) == status["n_tasks"]
    assert {"id", "category", "difficulty", "reviewed"} <= set(status["tasks"][0])
    assert sum(status["difficulties"].values()) == status["n_tasks"]


# ----------------------------------------------------------------------- progress


def test_empty_store_is_a_state_with_the_next_command(tmp_path: Path) -> None:
    progress = evaluation_progress(tmp_path / "store", _loaded())
    assert progress["latest_run"] is None
    assert progress["history"] == []
    assert progress["regression"]["status"] == "not_enough_runs"
    assert any("enzyme-x benchmark" in note for note in progress["regression"]["disclosed"])
    assert progress["review_queue"]["n_packets"] == 0
    assert progress["store"].endswith("store")


def test_one_run_cannot_be_compared_with_itself(tmp_path: Path) -> None:
    store = EvaluationStore(tmp_path / "store")
    store.save(_record("run-one"))
    progress = evaluation_progress(tmp_path / "store", _loaded())
    assert progress["latest_run"]["run_id"] == "run-one"
    assert progress["regression"]["status"] == "not_enough_runs"
    assert any("only one stored run" in note for note in progress["regression"]["disclosed"])


def test_two_runs_are_ordered_oldest_first_and_gated(tmp_path: Path) -> None:
    store = EvaluationStore(tmp_path / "store")
    store.save(_record("run-old", started_at="2026-01-01T00:00:00+00:00"))
    store.save(_record("run-new", started_at="2026-01-02T00:00:00+00:00"))

    progress = evaluation_progress(tmp_path / "store", _loaded())
    assert [item["run_id"] for item in progress["history"]] == ["run-old", "run-new"]
    regression = progress["regression"]
    assert regression["baseline_run"] == "run-old"
    assert regression["candidate_run"] == "run-new"
    assert regression["status"] == "pass"
    assert regression["outcomes"], "a gate without outcomes would hide what it looked at"


def test_a_metric_drop_shows_as_a_failed_gate(tmp_path: Path) -> None:
    store = EvaluationStore(tmp_path / "store")
    store.save(_record("run-old", started_at="2026-01-01T00:00:00+00:00"))
    store.save(_record("run-new", missed=6, started_at="2026-01-02T00:00:00+00:00"))
    progress = evaluation_progress(tmp_path / "store", _loaded())
    assert progress["regression"]["status"] == "fail"
    assert progress["regression"]["n_failed"] >= 1
    assert any(item["verdict"] == "fail" for item in progress["regression"]["outcomes"])


def test_cross_digest_comparison_is_skipped_not_guessed(tmp_path: Path) -> None:
    baseline = _record("run-old", digest="digest-a")
    candidate = _record("run-new", digest="digest-b")
    regression = regression_between(baseline, candidate)
    assert regression["status"] == "skipped"
    assert regression["outcomes"] == []
    assert any("different suite digests" in note for note in regression["disclosed"])


def test_a_corrupt_run_is_reported_not_fatal(tmp_path: Path) -> None:
    store = EvaluationStore(tmp_path / "store")
    store.save(_record("run-good"))
    broken = tmp_path / "store" / "run-broken"
    broken.mkdir(parents=True)
    (broken / "record.json").write_text("{ not json", encoding="utf-8")

    progress = evaluation_progress(tmp_path / "store", _loaded())
    assert progress["latest_run"]["run_id"] == "run-good"
    assert progress["unreadable_runs"], "a half-written run must be named, not silently dropped"


def test_review_queue_counts_packets_and_cases(tmp_path: Path) -> None:
    store = EvaluationStore(tmp_path / "store")
    store.save(_record("run-one"))
    packet = tmp_path / "store" / "run-one" / "review_packet.json"
    packet.write_text(
        json.dumps({"packet_id": "pkt-1", "cases": [{"case_id": "a"}, {"case_id": "b"}]}),
        encoding="utf-8",
    )
    queue = review_queue(tmp_path / "store")
    assert queue["n_packets"] == 1
    assert queue["n_cases"] == 2
    assert queue["packets"][0]["has_report"] is False


# ------------------------------------------------------------------------ policy


def test_policy_status_reads_the_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    from enzyme_x.config import get_settings, reset_settings_cache

    reset_settings_cache()
    try:
        settings = get_settings()
        from enzyme_x.policy.audit import JsonlPolicyAuditSink, build_record
        from enzyme_x.policy.contracts import (
            Capability,
            PolicyDecision,
            PolicyVerdict,
            Principal,
            ReasonCode,
        )

        sink = JsonlPolicyAuditSink(settings.resolved_policy_audit_path)
        for decision, action in (
            (PolicyDecision.DENY, "tpa.release"),
            (PolicyDecision.ALLOW, "dataset.read"),
        ):
            sink.record(
                build_record(
                    principal=Principal.agent("ops-test", session_id="session-1"),
                    action=action,
                    verdict=PolicyVerdict(
                        decision=decision,
                        reason=ReasonCode.ROLE_NOT_PERMITTED,
                        explanation="test decision",
                    ),
                    tool=action,
                    capability=Capability.READ,
                )
            )

        status = policy_status(settings)
        assert status["available"] is True
        assert status["counts"] == {"deny": 1, "allow": 1}
        assert status["chain"]["ok"] is True
        assert status["recent"], "recent decisions are what an operator actually reads"
    finally:
        reset_settings_cache()


# -------------------------------------------------------------------------- data


def test_unreadable_database_is_a_sentence_not_a_stack_trace() -> None:
    snapshot = data_snapshot(_UnreadableSession())
    assert snapshot["available"] is False
    error = snapshot["error"]
    assert "no such table" in error
    assert "[SQL:" not in error, "card text must not carry driver SQL"
    assert "\n" not in error


# ---------------------------------------------------------------------- readiness


def _fake_evaluation(*, violations: bool = False, completed: int = 12, n_tasks: int = 12):  # type: ignore[no-untyped-def]
    suite = suite_status(_loaded())
    latest = {
        "run_id": "run-x",
        "completed": completed,
        "n_tasks": n_tasks,
        "policy_violations": ["task-0"] if violations else [],
        "metrics": {"task_completion": completed / n_tasks, "policy_violation_rate": 0.0},
    }
    return {
        "suite": suite,
        "latest_run": latest,
        "latest_detail": {"failures": []},
        "history": [latest],
        "regression": {"status": "pass", "outcomes": [], "disclosed": [], "n_failed": 0},
        "review_queue": {"packets": [], "n_packets": 0, "n_cases": 0},
        "unreadable_runs": [],
        "store": "store",
    }


def _rows(statuses: dict[str, str]) -> dict[str, dict]:  # type: ignore[type-arg]
    rows = readiness(
        product={"package_version": "1.0.0"},
        evaluation=_fake_evaluation(violations=statuses.get("violations") == "1"),
        policy={
            "available": True,
            "enforced": True,
            "counts": {"allow": 3},
            "total": 3,
            "chain": {"ok": statuses.get("chain", "1") == "1"},
        },
        data={"available": statuses.get("data", "1") == "1", "experiments_total": 5},
    )
    return {row["area"]: row for row in rows}


def test_readiness_areas_are_all_present() -> None:
    rows = _rows({})
    assert set(rows) == {"Database", "Evaluation", "Reference review", "Policy"}


def test_readiness_flags_policy_violations_and_a_broken_chain() -> None:
    rows = _rows({"violations": "1", "chain": "0"})
    assert rows["Evaluation"]["status"] == "attention"
    assert rows["Policy"]["status"] == "attention"
    assert "BROKEN" in rows["Policy"]["headline"]


def test_readiness_without_a_database_says_how_to_create_one() -> None:
    rows = _rows({"data": "0"})
    assert rows["Database"]["status"] == "missing"
    assert rows["Database"]["next_action"] == "enzyme-x init"


def test_readiness_without_a_run_says_which_command_runs_it() -> None:
    evaluation = _fake_evaluation()
    evaluation["latest_run"] = None
    rows = {
        row["area"]: row
        for row in readiness(
            product={},
            evaluation=evaluation,
            policy={"available": False, "enforced": True},
            data={"available": False},
        )
    }
    assert rows["Evaluation"]["status"] == "missing"
    assert rows["Evaluation"]["next_action"] == "enzyme-x benchmark"
    assert rows["Policy"]["status"] == "partial"


def test_summarise_run_totals_usage_across_tasks() -> None:
    summary = summarise_run(_record("run-x", n_tasks=3, cost=0.25))
    assert summary["n_tasks"] == 3
    assert summary["completed"] == 3
    assert summary["usage"]["cost_usd"] == pytest.approx(0.75)
    assert summary["usage"]["tokens"] == 30
    assert summary["metrics"]["task_completion"] == 1.0


# ------------------------------------------------------------------ composition


def test_summary_degrades_when_nothing_is_configured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    from enzyme_x.config import get_settings, reset_settings_cache

    reset_settings_cache()
    try:
        settings = get_settings()
        summary = operations_summary(
            settings=settings, loaded=_loaded(), session=_UnreadableSession()
        )
    finally:
        reset_settings_cache()

    assert summary["product"]["package_version"]
    assert summary["data"]["available"] is False
    assert summary["evaluation"]["latest_run"] is None
    areas = {row["area"]: row for row in summary["readiness"]}
    assert areas["Evaluation"]["status"] == "missing"
    assert areas["Reference review"]["status"] == "blocked"
    # The whole board must still serialise as JSON, whatever is missing.
    assert json.dumps(summary, default=str)


def test_summary_reads_a_stored_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_DATA_DIR", str(tmp_path / "data"))
    from enzyme_x.config import get_settings, reset_settings_cache

    reset_settings_cache()
    try:
        settings = get_settings()
        store = EvaluationStore(settings.evaluation_path)
        store.save(_record("run-one"))
        summary = operations_summary(
            settings=settings, loaded=_loaded(), session=_UnreadableSession(), include_policy=False
        )
    finally:
        reset_settings_cache()

    assert summary["evaluation"]["latest_run"]["run_id"] == "run-one"
    assert summary["evaluation"]["latest_detail"]["metric_values"]
    tasks = summary["evaluation"]["latest_detail"]["tasks"]
    assert len(tasks) == 12
    assert {"task_id", "completed", "checks", "usage"} <= set(tasks[0])
    areas = {row["area"]: row for row in summary["readiness"]}
    assert areas["Evaluation"]["status"] == "ready"
