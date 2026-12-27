"""Runtime enforcement: budgets, deadlines, cancellation, retries, depth.

Everything uses the offline fake adapter; no network, no SDK, no model.
"""

from __future__ import annotations

import threading
import time

import pytest

from enzyme_x.agent_harness.config import HarnessConfig
from enzyme_x.agent_harness.exceptions import (
    AgentHarnessError,
    DeadlineExceeded,
    DelegationDepthExceeded,
    HarnessNotConfigured,
    InvalidTaskTransition,
    TaskNotFound,
)
from enzyme_x.agent_harness.factory import HarnessDependencies, create_harness
from enzyme_x.agent_harness.runtime import FakeAgentAdapter, FakeStep
from enzyme_x.agent_harness.schemas import (
    AgentRole,
    CheckpointIdentity,
    TaskRequest,
    TaskStatus,
)
from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.agent_harness_models import AgentHarnessTask


def _harness(settings, session_factory, adapter, **config_overrides):
    config = HarnessConfig.fake(**config_overrides)
    return create_harness(
        config,
        HarnessDependencies(
            session_factory=session_factory,
            settings=settings,
            adapter=adapter,
            backoff_sleep=lambda _seconds: None,
        ),
    )


def _request(egir_session, **overrides) -> TaskRequest:
    payload = {"objective_x": "audit TPA release evidence"}
    payload.update(overrides.pop("payload", {}))
    objective = overrides.pop("objective", "Audit TPA release evidence")
    return TaskRequest(
        session_id=egir_session.id, objective=objective, payload=payload, **overrides
    )


# ---------------------------------------------------------------------------
# happy path + identity
# ---------------------------------------------------------------------------
def test_completed_task_records_usage_events_and_checkpoint(
    db, settings, session_factory, egir_session
):
    adapter = FakeAgentAdapter(script=[FakeStep(text="proposal", input_tokens=20, output_tokens=8)])
    with _harness(settings, session_factory, adapter) as harness:
        result = harness.run_research_task(_request(egir_session))

        assert result.status is TaskStatus.COMPLETED
        assert result.output == "proposal"
        assert result.usage.model_calls == 1
        assert result.usage.total_tokens == 28
        assert result.checkpoint_ids
        assert result.route.selected is not None

        identity = CheckpointIdentity(session_id=egir_session.id, task_id=result.task_id)
        assert result.thread_id == identity.thread_id()

        view = harness.get_task_status(result.thread_id)
        assert view.status is TaskStatus.COMPLETED
        assert view.session_id == egir_session.id
        assert view.route is not None and view.route.rationale
        assert view.last_event_sequence >= 4

        events = [event.event_type.value for event in harness.stream_events(result.thread_id)]
        assert events[0] == "task_created"
        assert "route_decided" in events
        assert events[-1] == "task_completed"

    row = db.query(AgentHarnessTask).filter_by(thread_id=result.thread_id).one()
    assert row.status == "completed"
    assert row.payload_keys == ["objective_x"]  # values are not duplicated into the row
    assert row.route["rationale"]
    assert row.events and row.events[-1]["event_type"] == "task_completed"


def test_unknown_session_or_iteration_is_rejected(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter()
    with _harness(settings, session_factory, adapter) as harness:
        with pytest.raises(NotFoundError):
            harness.run_research_task(TaskRequest(session_id="does-not-exist", objective="x"))
        with pytest.raises(NotFoundError):
            harness.run_research_task(
                TaskRequest(session_id=egir_session.id, iteration_id="no-iteration", objective="x")
            )


def test_disabled_harness_refuses_to_run(settings, session_factory, egir_session):
    config = HarnessConfig.fake().model_copy(update={"enabled": False})
    harness = create_harness(
        config,
        HarnessDependencies(
            session_factory=session_factory, settings=settings, adapter=FakeAgentAdapter()
        ),
    )
    with harness, pytest.raises(HarnessNotConfigured):
        harness.run_research_task(_request(egir_session))


def test_oversized_payload_is_rejected(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter()
    with _harness(settings, session_factory, adapter, max_payload_bytes=1024) as harness:
        with pytest.raises(AgentHarnessError, match="payload"):
            harness.run_research_task(_request(egir_session, payload={"blob": "x" * 4000}))


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------
def test_model_call_budget_is_enforced(db, settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(model_calls=5)])
    with _harness(settings, session_factory, adapter, max_model_calls=2) as harness:
        result = harness.run_research_task(_request(egir_session))
    assert result.status is TaskStatus.BUDGET_EXHAUSTED
    assert result.error_class == "BudgetExceeded"
    assert "max_model_calls" in (result.error or "")


def test_token_budget_is_enforced(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(
        script=[FakeStep(model_calls=3, input_tokens=100, output_tokens=100)]
    )
    with _harness(settings, session_factory, adapter, max_tokens=150) as harness:
        result = harness.run_research_task(_request(egir_session))
    assert result.status is TaskStatus.BUDGET_EXHAUSTED
    assert "max_tokens" in (result.error or "")


def test_tool_call_budget_is_enforced(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(tool_calls=4)])
    with _harness(settings, session_factory, adapter, max_tool_calls=2) as harness:
        result = harness.run_research_task(_request(egir_session))
    assert result.status is TaskStatus.BUDGET_EXHAUSTED
    assert "max_tool_calls" in (result.error or "")


def test_cost_budget_is_enforced(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(model_calls=3, cost_per_call_usd=0.5)])
    with _harness(settings, session_factory, adapter, max_cost_usd=0.6) as harness:
        result = harness.run_research_task(_request(egir_session))
    assert result.status is TaskStatus.BUDGET_EXHAUSTED
    assert "max_cost_usd" in (result.error or "")


# ---------------------------------------------------------------------------
# deadlines and cancellation
# ---------------------------------------------------------------------------
def test_deadline_stops_a_slow_adapter(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(delay_seconds=5.0)])
    started = time.monotonic()
    with _harness(settings, session_factory, adapter, task_wall_clock_seconds=0.2) as harness:
        result = harness.run_research_task(_request(egir_session))
    elapsed = time.monotonic() - started
    assert result.status is TaskStatus.TIMED_OUT
    assert result.error_class in {"DeadlineExceeded", "TaskCancelled"}
    assert elapsed < 2.0


def test_cancellation_interrupts_a_running_task(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(delay_seconds=10.0)])
    harness = _harness(settings, session_factory, adapter, task_wall_clock_seconds=30)
    holder: dict[str, str] = {}
    thread = threading.Thread(
        target=lambda: holder.update(
            thread_id=harness.run_research_task(_request(egir_session)).thread_id
        )
    )
    # Start the run in a thread, wait until the row exists, then cancel it.
    thread.start()
    deadline = time.monotonic() + 5
    while "thread_id" not in holder and time.monotonic() < deadline:
        time.sleep(0.02)
        try:
            with harness.runtime._db() as db:  # noqa: SLF001 - test observation
                row = (
                    db.query(AgentHarnessTask).order_by(AgentHarnessTask.created_at.desc()).first()
                )
                if row is not None:
                    holder.setdefault("thread_id", row.thread_id)
        except Exception:  # pragma: no cover
            pass
    assert "thread_id" in holder
    view = harness.cancel_task(holder["thread_id"], reason="operator stop")
    assert view.status is TaskStatus.CANCELLED
    thread.join(timeout=10)
    status = harness.get_task_status(holder["thread_id"])
    assert status.status is TaskStatus.CANCELLED
    # Cancelling an already-cancelled task is idempotent.
    assert harness.cancel_task(holder["thread_id"]).status is TaskStatus.CANCELLED
    harness.close()


def test_cancelled_task_cannot_be_resumed(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(pause=True, pause_reason="needs review")])
    with _harness(settings, session_factory, adapter) as harness:
        result = harness.run_research_task(_request(egir_session))
        assert result.status is TaskStatus.PAUSED
        harness.cancel_task(result.thread_id)
        with pytest.raises(InvalidTaskTransition):
            harness.resume_task(result.thread_id)


def test_status_of_unknown_thread_raises(settings, session_factory):
    with _harness(settings, session_factory, FakeAgentAdapter()) as harness:
        with pytest.raises(TaskNotFound):
            harness.get_task_status("egir:s:-:missing")


# ---------------------------------------------------------------------------
# retries
# ---------------------------------------------------------------------------
def test_retry_then_success(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(
        script=[
            FakeStep(raise_exc=RuntimeError("provider hiccup")),
            FakeStep(text="second attempt"),
        ]
    )
    with _harness(settings, session_factory, adapter, max_retries=1) as harness:
        result = harness.run_research_task(_request(egir_session))
        events = [event.event_type.value for event in harness.stream_events(result.thread_id)]
    assert result.status is TaskStatus.COMPLETED
    assert result.output == "second attempt"
    assert result.usage.retries == 1
    assert "retry_scheduled" in events


def test_retries_are_bounded(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(
        script=[FakeStep(raise_exc=RuntimeError(f"fail {n}")) for n in range(5)]
    )
    with _harness(settings, session_factory, adapter, max_retries=1) as harness:
        result = harness.run_research_task(_request(egir_session))
        assert result.status is TaskStatus.FAILED
        assert result.error_class == "AdapterExecutionError"
        assert result.usage.retries == 1
    assert len(adapter.calls) == 2  # initial attempt + 1 retry


def test_retry_backoff_is_bounded(settings, session_factory, egir_session):
    delays: list[float] = []
    config = HarnessConfig.fake(max_retries=3)
    adapter = FakeAgentAdapter(script=[FakeStep(raise_exc=RuntimeError("boom")) for _ in range(4)])
    harness = create_harness(
        config,
        HarnessDependencies(
            session_factory=session_factory,
            settings=settings,
            adapter=adapter,
            backoff_sleep=delays.append,
        ),
    )
    with harness:
        result = harness.run_research_task(_request(egir_session))
    assert result.status is TaskStatus.FAILED
    assert len(delays) == config.limits.max_retries
    assert all(delay <= config.limits.max_retry_delay_seconds for delay in delays)


# ---------------------------------------------------------------------------
# concurrency and delegation
# ---------------------------------------------------------------------------
def test_concurrency_is_bounded_by_max_workers(settings, session_factory, egir_session):
    lock = threading.Lock()
    state = {"current": 0, "peak": 0}

    def probe() -> None:
        with lock:
            state["current"] += 1
            state["peak"] = max(state["peak"], state["current"])
        time.sleep(0.05)
        with lock:
            state["current"] -= 1

    adapter = FakeAgentAdapter(script=[FakeStep(delay_seconds=0.05) for _ in range(3)])
    adapter.concurrent_probe = probe
    results: list = []

    with _harness(
        settings,
        session_factory,
        adapter,
        max_workers=1,
        task_wall_clock_seconds=20,
        session_wall_clock_seconds=60,
    ) as harness:
        threads = [
            threading.Thread(
                target=lambda: results.append(harness.run_research_task(_request(egir_session)))
            )
            for _ in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
    assert len(results) == 3
    assert state["peak"] == 1


def test_delegation_depth_is_enforced(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter()
    with _harness(settings, session_factory, adapter, max_delegation_depth=1) as harness:
        parent = harness.run_research_task(_request(egir_session, role=AgentRole.SUPERVISOR))
        child = harness.delegate(
            parent.thread_id,
            TaskRequest(
                session_id=egir_session.id, objective="worker subtask", role=AgentRole.WORKER
            ),
        )
        assert child.status is TaskStatus.COMPLETED
        assert child.usage.delegated_tasks == 0  # recorded on the parent, not the child
        child_view = harness.get_task_status(child.thread_id)
        assert child_view.delegation_depth == 1
        assert child_view.parent_thread_id == parent.thread_id
        with pytest.raises(DelegationDepthExceeded):
            harness.delegate(
                child.thread_id,
                TaskRequest(session_id=egir_session.id, objective="grandchild"),
            )
        with pytest.raises(TaskNotFound):
            harness.delegate(
                "egir:s:-:ghost", TaskRequest(session_id=egir_session.id, objective="x")
            )


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------
def test_paused_task_resumes_with_checkpoint_history(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(
        script=[FakeStep(text="supervisor plan", pause=True, pause_reason="needs critic")]
    )
    with _harness(settings, session_factory, adapter) as harness:
        first = harness.run_research_task(_request(egir_session))
        assert first.status is TaskStatus.PAUSED
        adapter.queue(FakeStep(text="resumed result"))
        second = harness.resume_task(first.thread_id)
        assert second.status is TaskStatus.COMPLETED
        assert second.resumed is True
        assert second.output == "resumed result"
        assert len(second.checkpoint_ids) >= len(first.checkpoint_ids)
        events = [event.event_type.value for event in harness.stream_events(first.thread_id)]
        assert "task_resumed" in events
        assert adapter.calls[-1]["resumed"] is True


def test_completed_task_cannot_be_resumed(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter()
    with _harness(settings, session_factory, adapter) as harness:
        result = harness.run_research_task(_request(egir_session))
        with pytest.raises(InvalidTaskTransition):
            harness.resume_task(result.thread_id)


def test_failed_task_can_be_resumed(settings, session_factory, egir_session):
    adapter = FakeAgentAdapter(script=[FakeStep(raise_exc=RuntimeError("transient"))])
    with _harness(settings, session_factory, adapter, max_retries=0) as harness:
        first = harness.run_research_task(_request(egir_session))
        assert first.status is TaskStatus.FAILED
        adapter.queue(FakeStep(text="recovered"))
        second = harness.resume_task(first.thread_id)
        assert second.status is TaskStatus.COMPLETED
        assert second.task_id == first.task_id


def test_routing_failure_marks_task_failed(settings, session_factory, egir_session, db):
    """An unroutable role fails explicitly instead of inventing a model."""
    from enzyme_x.agent_harness.exceptions import RoutingError

    adapter = FakeAgentAdapter()
    base = HarnessConfig.fake()
    config = base.model_copy(
        update={
            "roles": {
                "supervisor": base.roles["supervisor"],
                "worker": base.roles["worker"],
            }
        }
    )
    harness = create_harness(
        config,
        HarnessDependencies(session_factory=session_factory, settings=settings, adapter=adapter),
    )
    with harness, pytest.raises(RoutingError):
        harness.run_research_task(
            TaskRequest(session_id=egir_session.id, objective="no critic", role=AgentRole.CRITIC)
        )
    rows = db.query(AgentHarnessTask).all()
    assert rows and rows[-1].status == "failed"
    assert rows[-1].error_class == "RoutingError"


def test_initialisation_makes_no_network_calls(
    settings, session_factory, monkeypatch, egir_session
):
    """Creating a harness and running a fake task must not open a socket."""
    import socket

    def _boom(*args, **kwargs):  # pragma: no cover - only fires on regression
        raise AssertionError("network access attempted during offline harness use")

    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    adapter = FakeAgentAdapter(script=[FakeStep(text="offline")])
    with _harness(settings, session_factory, adapter) as harness:
        assert harness.capabilities()["adapter_available"] is True
        result = harness.run_research_task(_request(egir_session))
    assert result.status is TaskStatus.COMPLETED
    assert result.output == "offline"


def test_deadline_cancels_sleeping_adapter(settings, session_factory, egir_session):
    """The envelope itself refuses work after its deadline (cooperative guard)."""
    from enzyme_x.agent_harness.runtime import CancelToken, TaskEnvelope, UsageMeter
    from enzyme_x.agent_harness.schemas import ModelSelection

    meter = UsageMeter(HarnessConfig.fake().limits, start=time.monotonic())
    envelope = TaskEnvelope(
        task_id="t",
        thread_id="egir:s:-:t",
        request=TaskRequest(session_id=egir_session.id, objective="x"),
        role=AgentRole.WORKER,
        selection=ModelSelection(role=AgentRole.WORKER, provider="p", model_alias="a"),
        provider=HarnessConfig.fake().providers[0],
        role_config=HarnessConfig.fake().roles["worker"],
        messages=[],
        limits=HarnessConfig.fake().limits,
        budget=HarnessConfig.fake().limits
        and __import__(
            "enzyme_x.agent_harness.schemas", fromlist=["BudgetSnapshot"]
        ).BudgetSnapshot(max_model_calls=5, max_tool_calls=5, max_tokens=100),
        meter=meter,
        cancel=CancelToken(),
        deadline=time.monotonic() - 1,
    )
    with pytest.raises(DeadlineExceeded):
        envelope.check()
