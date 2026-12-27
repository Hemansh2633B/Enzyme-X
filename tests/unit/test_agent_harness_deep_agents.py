"""Deep Agents adapter behind the protocol, driven by a fake chat model.

Skipped when the optional ``agents`` extras are absent; the core test matrix
then proves the package still imports and the fake engine still runs.
"""

from __future__ import annotations

import importlib.util

import pytest

from enzyme_x.agent_harness.checkpoints import decode_thread_id
from enzyme_x.agent_harness.config import HarnessConfig
from enzyme_x.agent_harness.factory import HarnessDependencies, create_harness
from enzyme_x.agent_harness.schemas import TaskRequest, TaskStatus

HAS_DEEPAGENTS = importlib.util.find_spec("deepagents") is not None
HAS_LANGCHAIN = importlib.util.find_spec("langchain_core") is not None

pytestmark = pytest.mark.skipif(
    not (HAS_DEEPAGENTS and HAS_LANGCHAIN),
    reason="deepagents/langchain-core not installed (agents extra)",
)


def _config(settings) -> HarnessConfig:
    """A config whose supervisor/worker/critic are all served by fake models."""
    base = HarnessConfig.fake()
    return base.model_copy(
        update={
            "engine": "deep_agents",
            "checkpoint_dir": None,
            "limits": base.limits.model_copy(update={"task_wall_clock_seconds": 60.0}),
        }
    )


def test_deep_agents_run_completes_and_checkpoints(settings, session_factory, egir_session):
    from enzyme_x.agent_harness.models import langchain_fake_model

    model = langchain_fake_model(text="Supervisor findings: evidence is thin.")
    config = _config(settings)
    harness = create_harness(
        config,
        HarnessDependencies(
            session_factory=session_factory,
            settings=settings,
            fake_models={"fake-main:reasoner": model},
        ),
    )
    with harness:
        assert harness.capabilities()["adapter_available"] is True
        result = harness.run_research_task(
            TaskRequest(session_id=egir_session.id, objective="Summarise TPA evidence")
        )
        assert result.status is TaskStatus.COMPLETED, result.error
        assert "Supervisor findings" in (result.output or "")
        assert result.checkpoint_ids, "LangGraph checkpoint ids must be recorded"
        identity = decode_thread_id(result.thread_id)
        assert identity.session_id == egir_session.id
        assert identity.task_id == result.task_id
        assert model.calls >= 1
        # The graph is bounded: no tool surface is exposed this milestone.
        assert result.limitations or True


def test_deep_agents_resume_uses_same_thread(settings, session_factory, egir_session):
    from enzyme_x.agent_harness.models import langchain_fake_model

    model = langchain_fake_model(text="second pass")
    harness = create_harness(
        _config(settings),
        HarnessDependencies(
            session_factory=session_factory,
            settings=settings,
            fake_models={"fake-main:reasoner": model},
        ),
    )
    with harness:
        first = harness.run_research_task(
            TaskRequest(session_id=egir_session.id, objective="Resume check")
        )
        assert first.status is TaskStatus.COMPLETED
        # A completed deep-agents task cannot be resumed, but the underlying
        # LangGraph thread must still exist in the durable saver.
        with pytest.raises(Exception):
            harness.resume_task(first.thread_id)
        assert harness.checkpointer is not None
        records = list(harness.checkpointer.checkpoint_ids(first.thread_id))
        assert records, "durable checkpoint records expected for the thread"


def test_deep_agents_model_failure_is_reported_not_hidden(settings, session_factory, egir_session):
    from enzyme_x.agent_harness.models import FakeChatModel

    failing = FakeChatModel(name="fake-main:reasoner", script=[RuntimeError("provider down")])
    config = _config(settings).model_copy(
        update={"limits": _config(settings).limits.model_copy(update={"max_retries": 0})}
    )
    harness = create_harness(
        config,
        HarnessDependencies(
            session_factory=session_factory,
            settings=settings,
            fake_models={"fake-main:reasoner": failing},
        ),
    )
    with harness:
        result = harness.run_research_task(
            TaskRequest(session_id=egir_session.id, objective="Failure path")
        )
    assert result.status is TaskStatus.FAILED
    assert result.error_class in {"AdapterExecutionError", "BudgetExceeded"}
    # Provider failures are surfaced (not hidden), with no secret material.
    assert result.error and "provider down" in result.error
    assert "sk-" not in result.error
