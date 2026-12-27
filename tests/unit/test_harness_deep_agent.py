"""Deep Agents adapter: constrained tool surface, explicit model, honest states.

Skipped when the optional ``deepagents`` extra (and its LangChain stack) is not
installed. A fake chat model stands in for a provider; no network is used.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import pytest

from enzyme_x.harness.contracts import HarnessEngine, HarnessRunState, StepStatus
from enzyme_x.harness.engine import HarnessRunContext
from enzyme_x.harness.errors import HarnessNotConfigured
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.harness.service import HarnessService
from enzyme_x.harness.tools import ToolContext

HAS_DEEPAGENTS = importlib.util.find_spec("deepagents") is not None
HAS_LANGCHAIN = importlib.util.find_spec("langchain_core") is not None

pytestmark = pytest.mark.skipif(
    not (HAS_DEEPAGENTS and HAS_LANGCHAIN),
    reason="deepagents/langchain-core not installed (deepagents extra)",
)


def _fake_model_class():  # type: ignore[no-untyped-def]
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from pydantic import Field

    class ToolCallingFakeModel(BaseChatModel):
        """Fake model: one optional tool call, then a final summary."""

        model_name: str = "fake-harness-model"
        tool_call_name: str | None = None
        tool_call_args: dict[str, Any] = Field(default_factory=dict)
        calls: int = 0
        seen_tools: list[list[str]] = Field(default_factory=list)

        @property
        def _llm_type(self) -> str:
            return "enzyme_x_fake"

        def _get_ls_params(self, **kwargs: Any) -> dict[str, Any]:
            return {"ls_provider": "enzyme_x_fake", "ls_model_name": self.model_name}

        def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            self.seen_tools.append([getattr(tool, "name", str(tool)) for tool in tools])
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            has_tool_result = any(getattr(message, "type", "") == "tool" for message in messages)
            if self.tool_call_name and self.calls == 1 and not has_tool_result:
                message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": self.tool_call_name,
                            "args": self.tool_call_args,
                            "id": "call-1",
                        }
                    ],
                )
            else:
                message = AIMessage(content="Harness run finished; see tool results.")
            return ChatResult(generations=[ChatGeneration(message=message)])

    return ToolCallingFakeModel


def test_excluded_builtin_tools_cover_the_dangerous_suite() -> None:
    from typing import get_args

    from deepagents import FsToolName

    from enzyme_x.harness.deep_agent import EXCLUDED_BUILTIN_TOOLS

    fs_tools = set(get_args(FsToolName))
    assert fs_tools, "expected deepagents to declare its filesystem tool names"
    assert fs_tools <= EXCLUDED_BUILTIN_TOOLS
    assert {"execute", "task"} <= EXCLUDED_BUILTIN_TOOLS


def test_tool_wrappers_use_provider_safe_names_and_policy(db, settings, egir_session) -> None:
    from enzyme_x.harness.deep_agent import build_langchain_tools, langchain_tool_name
    from enzyme_x.harness.toolset import build_default_registry

    policy = HarnessPolicy()
    registry = build_default_registry(policy)
    ctx = ToolContext(
        db=db,
        settings=settings,
        session_id=egir_session.id,
        run_id="run",
        actor="tester",
        engine="deep_agent",
    )
    tools = build_langchain_tools(registry, ctx, approved_steps=frozenset())
    names = {tool.name for tool in tools}
    assert names == {langchain_tool_name(spec.name) for spec in registry.specs()}
    assert all("." not in name for name in names)
    overview = next(tool for tool in tools if tool.name == "research_session_overview")
    assert "Risk class: read_only" in overview.description
    assert "enzyme_x.research.orchestrator" in overview.description


def test_engine_requires_an_explicit_model(db, settings, egir_session) -> None:
    from enzyme_x.harness.deep_agent import DeepAgentEngine
    from enzyme_x.harness.toolset import build_default_registry

    engine = DeepAgentEngine(settings=settings, registry=build_default_registry())
    run = HarnessService(db, settings).create_run(
        "no model", session_id=egir_session.id, engine="deep_agent"
    )
    tool_ctx = ToolContext(
        db=db,
        settings=settings,
        session_id=egir_session.id,
        run_id=run.run_id,
        engine="deep_agent",
    )
    context = HarnessRunContext(
        run_id=run.run_id,
        session_id=egir_session.id,
        objective="no model",
        tool_context=tool_ctx,
        policy=HarnessPolicy(),
        engine=HarnessEngine.DEEP_AGENT,
        thread_id=run.thread_id,
    )
    with pytest.raises(HarnessNotConfigured):
        engine.execute(context)


def test_fake_agent_executes_only_harness_tools(db, settings, egir_session) -> None:
    from enzyme_x.harness.deep_agent import DeepAgentEngine
    from enzyme_x.harness.toolset import build_default_registry

    settings.harness_deep_agent_model = "enzyme_x_fake:fake-harness-model"
    service = HarnessService(db, settings)
    run = service.create_run("agent explore", session_id=egir_session.id, engine="deep_agent")
    model = _fake_model_class()(tool_call_name="research_session_overview")
    policy = HarnessPolicy()
    tool_ctx = ToolContext(
        db=db,
        settings=settings,
        session_id=egir_session.id,
        run_id=run.run_id,
        actor="tester",
        engine="deep_agent",
    )
    context = HarnessRunContext(
        run_id=run.run_id,
        session_id=egir_session.id,
        objective="explore",
        tool_context=tool_ctx,
        policy=policy,
        engine=HarnessEngine.DEEP_AGENT,
        thread_id=run.thread_id,
        checkpoint_store=service.checkpoint_store,
    )
    engine = DeepAgentEngine(
        settings=settings,
        registry=build_default_registry(policy),
        model_factory=lambda spec: model,
    )
    result = engine.execute(context)
    assert result.state is HarnessRunState.COMPLETED
    assert len(result.steps) == 1
    assert result.steps[0].tool == "research.session_overview"
    assert result.steps[0].status is StepStatus.COMPLETED
    assert result.summary and "finished" in result.summary
    # The model only ever saw harness tools — no filesystem/shell/subagent tools.
    assert model.seen_tools
    for seen in model.seen_tools:
        assert "execute" not in seen
        assert "write_file" not in seen
        assert "task" not in seen
        assert all("_" in name or name.isalpha() for name in seen)


def test_agent_approval_gated_tool_reports_pending(
    db, settings, egir_session, staged_claim
) -> None:
    from enzyme_x.harness.deep_agent import DeepAgentEngine
    from enzyme_x.harness.toolset import build_default_registry

    settings.harness_deep_agent_model = "enzyme_x_fake:fake-harness-model"
    service = HarnessService(db, settings)
    run = service.create_run("agent governance", session_id=egir_session.id, engine="deep_agent")
    model = _fake_model_class()(
        tool_call_name="evidence_apply_claim",
        tool_call_args={"claim_id": staged_claim.id},
    )
    policy = HarnessPolicy()
    tool_ctx = ToolContext(
        db=db,
        settings=settings,
        session_id=egir_session.id,
        run_id=run.run_id,
        actor="tester",
        engine="deep_agent",
    )
    context = HarnessRunContext(
        run_id=run.run_id,
        session_id=egir_session.id,
        objective="promote",
        tool_context=tool_ctx,
        policy=policy,
        engine=HarnessEngine.DEEP_AGENT,
        thread_id=run.thread_id,
        checkpoint_store=service.checkpoint_store,
    )
    engine = DeepAgentEngine(
        settings=settings,
        registry=build_default_registry(policy),
        model_factory=lambda spec: model,
    )
    result = engine.execute(context)
    assert result.state is HarnessRunState.AWAITING_APPROVAL
    assert result.pending_step == "tool.evidence.apply_claim"
    assert result.steps[0].status is StepStatus.AWAITING_APPROVAL
    assert any("EGIR decision" in item for item in result.limitations)
