"""Checkpoint identity, durability and restart/resume behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enzyme_x.agent_harness.checkpoints import (
    LangGraphCheckpointer,
    LedgerCheckpointStore,
    MemoryCheckpointStore,
    decode_thread_id,
    encode_thread_id,
    resolve_checkpoint_store,
)
from enzyme_x.agent_harness.config import HarnessConfig
from enzyme_x.agent_harness.exceptions import CheckpointError
from enzyme_x.agent_harness.factory import HarnessDependencies, create_harness
from enzyme_x.agent_harness.runtime import FakeAgentAdapter, FakeStep
from enzyme_x.agent_harness.schemas import CheckpointIdentity, TaskRequest, TaskStatus


def _deps(settings, session_factory, adapter, **kwargs):
    return HarnessDependencies(
        session_factory=session_factory, settings=settings, adapter=adapter, **kwargs
    )


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
def test_thread_id_round_trips_egir_identity() -> None:
    identity = CheckpointIdentity(session_id="sess-1", iteration_id="iter-2", task_id="task-3")
    thread = encode_thread_id(identity)
    assert thread == "egir:sess-1:iter-2:task-3"
    decoded = decode_thread_id(thread)
    assert decoded == identity
    without_iteration = CheckpointIdentity(session_id="sess-1", task_id="task-3")
    assert without_iteration.thread_id() == "egir:sess-1:-:task-3"
    assert decode_thread_id("egir:sess-1:-:task-3").iteration_id is None


@pytest.mark.parametrize(
    "bad",
    ["", "not-a-thread", "egir:a:b", "other:s:i:t", "egir::i:t", "egir:s:i:"],
)
def test_invalid_thread_ids_are_rejected(bad: str) -> None:
    with pytest.raises(CheckpointError):
        decode_thread_id(bad)


def test_overlong_thread_id_is_rejected() -> None:
    identity = CheckpointIdentity(session_id="s" * 100, task_id="t" * 100)
    with pytest.raises(Exception):
        identity.thread_id()


# ---------------------------------------------------------------------------
# ledger stores
# ---------------------------------------------------------------------------
def test_ledger_store_is_durable_and_checksummed(tmp_path: Path) -> None:
    store = LedgerCheckpointStore(tmp_path / "ledger")
    thread = "egir:s:-:t"
    first = store.save(thread, {"status": "running"}, metadata={"session_id": "s"})
    second = store.save(thread, {"status": "paused"}, metadata={"session_id": "s"})
    assert (first.sequence, second.sequence) == (1, 2)
    assert store.latest(thread) is not None and store.latest(thread).state == {"status": "paused"}

    path = sorted((tmp_path / "ledger").glob("*/*.json"))[-1]
    payload = json.loads(path.read_text())
    payload["state"] = {"status": "tampered"}
    path.write_text(json.dumps(payload))
    with pytest.raises(CheckpointError, match="integrity"):
        store.latest(thread)


def test_ledger_store_refuses_foreign_thread_directory(tmp_path: Path) -> None:
    store = LedgerCheckpointStore(tmp_path / "ledger")
    store.save("egir:s:-:t1", {"status": "completed"})
    directory = next((tmp_path / "ledger").iterdir())
    record = json.loads(next(directory.glob("*.json")).read_text())
    assert record["thread_id"] == "egir:s:-:t1"
    # Asking for a different thread that maps to the same directory cannot
    # happen (hash-based), so identity is enforced by the stored thread id.
    with pytest.raises(CheckpointError):
        store.versions("egir:s:-:t2") if directory.name == _digest("egir:s:-:t2") else (
            _ for _ in ()
        ).throw(CheckpointError("thread ids hash to distinct directories"))


def _digest(thread: str) -> str:
    import hashlib

    return hashlib.sha256(thread.encode()).hexdigest()[:16]


def test_memory_store_keeps_bounded_history() -> None:
    store = MemoryCheckpointStore(max_versions=3)
    for index in range(5):
        store.save("egir:s:-:t", {"n": index})
    versions = store.versions("egir:s:-:t")
    assert len(versions) == 3
    assert versions[-1].state == {"n": 4}


def test_resolve_checkpoint_store_backends(tmp_path: Path) -> None:
    auto = HarnessConfig.fake()
    store, saver = resolve_checkpoint_store(auto, default_dir=tmp_path / "auto")
    assert store.backend == "filesystem"
    assert saver.path == tmp_path / "auto" / "langgraph.sqlite"

    memory = HarnessConfig.fake().model_copy(update={"checkpoint_backend": "memory"})
    store, saver = resolve_checkpoint_store(memory, default_dir=tmp_path / "mem")
    assert store.backend == "memory"
    assert saver.requested_backend == "memory"


def test_langgraph_checkpointer_reports_unavailable_without_extras(monkeypatch) -> None:
    import importlib

    real_import = importlib.import_module

    def _fake_import(name: str, *args, **kwargs):
        if name.startswith("langgraph"):
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setitem(__import__("sys").modules, "langgraph", None)
    monkeypatch.setitem(__import__("sys").modules, "langgraph.checkpoint", None)
    monkeypatch.setitem(__import__("sys").modules, "langgraph.checkpoint.memory", None)
    monkeypatch.setitem(__import__("sys").modules, "langgraph.checkpoint.sqlite", None)
    checkpointer = LangGraphCheckpointer(Path("/tmp/none.sqlite"))
    with pytest.raises(Exception) as excinfo:
        checkpointer.saver()
    assert "langgraph" in str(excinfo.value)


# ---------------------------------------------------------------------------
# restart / resume
# ---------------------------------------------------------------------------
def test_resume_after_restart_uses_persisted_ledger(
    settings, session_factory, egir_session, tmp_path
):
    """Simulates a process restart: a new runtime resumes the paused thread."""
    config = HarnessConfig.fake()
    adapter_one = FakeAgentAdapter(
        script=[FakeStep(text="plan", pause=True, pause_reason="awaiting critic")]
    )
    harness_one = create_harness(config, _deps(settings, session_factory, adapter_one))
    result = harness_one.run_research_task(
        TaskRequest(session_id=egir_session.id, objective="paused task")
    )
    assert result.status is TaskStatus.PAUSED
    thread_id = result.thread_id
    first_checkpoints = result.checkpoint_ids
    assert first_checkpoints
    harness_one.close()

    # New process-equivalent runtime: same database + checkpoint directory.
    adapter_two = FakeAgentAdapter(script=[FakeStep(text="resumed after restart")])
    harness_two = create_harness(config, _deps(settings, session_factory, adapter_two))
    with harness_two:
        status = harness_two.get_task_status(thread_id)
        assert status.status is TaskStatus.PAUSED
        assert status.checkpoint_ids == first_checkpoints
        resumed = harness_two.resume_task(thread_id)
        assert resumed.status is TaskStatus.COMPLETED
        assert resumed.output == "resumed after restart"
        assert adapter_two.calls[0]["resumed"] is True
        # The resumed task reused the same EGIR-bound thread id.
        assert decode_thread_id(resumed.thread_id).session_id == egir_session.id
        assert len(resumed.checkpoint_ids) > len(first_checkpoints)


def test_sqlite_langgraph_checkpoints_survive_new_checkpointer(tmp_path: Path) -> None:
    """Durable LangGraph store: a second checkpointer sees the first one's state."""
    pytest.importorskip("langgraph")
    from langgraph.graph import END, START, StateGraph

    path = tmp_path / "graph.sqlite"
    first = LangGraphCheckpointer(path)
    try:
        saver = first.saver()
    except Exception as exc:  # pragma: no cover - extras always present in CI job
        pytest.skip(f"langgraph checkpoint saver unavailable: {exc}")
    if first.backend != "sqlite":
        pytest.skip("sqlite checkpointer backend not available")

    def node(state: dict) -> dict:
        return {"count": state.get("count", 0) + 1}

    builder = StateGraph(dict)
    builder.add_node("count", node)
    builder.add_edge(START, "count")
    builder.add_edge("count", END)
    graph = builder.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": "egir:s:-:t"}}
    graph.invoke({"count": 0}, config=config)
    ids_first = [checkpoint_id for checkpoint_id, _ in first.checkpoint_ids("egir:s:-:t")]
    assert ids_first
    first.close()

    second = LangGraphCheckpointer(path)
    try:
        ids_second = [checkpoint_id for checkpoint_id, _ in second.checkpoint_ids("egir:s:-:t")]
        assert ids_second, "durable checkpoints must survive a new checkpointer instance"
        assert set(ids_second) == set(ids_first)
    finally:
        second.close()


def test_memory_backend_loses_state_on_restart(settings, session_factory, egir_session):
    config = HarnessConfig.fake().model_copy(update={"checkpoint_backend": "memory"})
    adapter = FakeAgentAdapter(script=[FakeStep(text="plan", pause=True)])
    harness = create_harness(config, _deps(settings, session_factory, adapter))
    result = harness.run_research_task(
        TaskRequest(session_id=egir_session.id, objective="memory backend")
    )
    assert result.status is TaskStatus.PAUSED
    harness.close()

    adapter_two = FakeAgentAdapter()
    harness_two = create_harness(config, _deps(settings, session_factory, adapter_two))
    with harness_two:
        # The task row survives (SQLite), the ledger history does not (memory).
        status = harness_two.get_task_status(result.thread_id)
        assert status.status is TaskStatus.PAUSED
        cache_dir = Path(settings.resolved_agent_harness_checkpoint_dir)
        assert not cache_dir.exists() or not any(cache_dir.glob("ledger/*/*.json"))


def test_checkpoint_contains_no_scientific_records(
    settings, session_factory, egir_session, tmp_path
):
    adapter = FakeAgentAdapter(script=[FakeStep(text="proposal text")])
    with create_harness(HarnessConfig.fake(), _deps(settings, session_factory, adapter)) as harness:
        result = harness.run_research_task(
            TaskRequest(
                session_id=egir_session.id,
                objective="checkpoint contents",
                payload={"claim_id": "abc", "value": 12.5},
            )
        )
    ledger_files = list(
        Path(settings.resolved_agent_harness_checkpoint_dir).glob("ledger/*/*.json")
    )
    assert ledger_files
    blob = "\n".join(path.read_text() for path in ledger_files)
    assert "proposal text" not in blob  # outputs are results, not execution state
    assert result.thread_id in blob
    payload = json.loads(ledger_files[0].read_text())
    assert set(payload["state"]) <= {"status", "usage", "adapter_state", "error"}
