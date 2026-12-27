"""Composition root: ``create_harness(config, dependencies)`` and the facade.

The facade exposes the milestone interface:

```
run_research_task(request) -> TaskResult
resume_task(thread_id)     -> TaskResult
cancel_task(thread_id)     -> TaskStatusView
get_task_status(thread_id) -> TaskStatusView
stream_events(thread_id)   -> Iterator[HarnessEvent]
```

Nothing here performs network I/O at construction time: building a harness only
validates configuration, resolves aliases and prepares clients.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from enzyme_x.agent_harness.checkpoints import (
    CheckpointStore,
    LangGraphCheckpointer,
    resolve_checkpoint_store,
)
from enzyme_x.agent_harness.config import HarnessConfig
from enzyme_x.agent_harness.exceptions import (
    HarnessConfigurationError,
    HarnessNotConfigured,
)
from enzyme_x.agent_harness.models import ChatModel
from enzyme_x.agent_harness.routing import ModelRouter, RoutingContext
from enzyme_x.agent_harness.runtime import (
    AgentAdapter,
    AgentHarnessRuntime,
    DeepAgentsAdapter,
    FakeAgentAdapter,
)
from enzyme_x.agent_harness.schemas import (
    AgentRole,
    HarnessEvent,
    TaskRequest,
    TaskResult,
    TaskStatusView,
)
from enzyme_x.agent_harness.telemetry import EventRecorder, EventSink, build_tracer


@dataclass
class HarnessDependencies:
    """Explicit dependencies. Nothing is imported from optional SDKs implicitly."""

    session_factory: sessionmaker[Session]
    settings: Any = None
    adapter: AgentAdapter | None = None
    checkpoint_store: CheckpointStore | None = None
    checkpointer: LangGraphCheckpointer | None = None
    recorder: EventRecorder | None = None
    fake_models: dict[str, ChatModel] = field(default_factory=dict)
    event_sinks: Sequence[EventSink] = ()
    system_prompt: str = ""
    clock: Callable[[], float] | None = None
    backoff_sleep: Callable[[float], None] | None = None


class UnavailableAdapter:
    """Placeholder used when the configured engine is not installed/enabled."""

    def __init__(self, engine: str, reason: str) -> None:
        self.engine = engine
        self.reason = reason

    def available(self) -> tuple[bool, str]:
        return False, self.reason

    def invoke(self, envelope: Any) -> Any:  # pragma: no cover - guarded earlier
        raise HarnessNotConfigured(self.reason)

    def stream(self, envelope: Any) -> Iterator[Any]:  # pragma: no cover
        raise HarnessNotConfigured(self.reason)


class AgentHarness:
    """Stable interface over the runtime (the only object callers need)."""

    def __init__(
        self,
        *,
        config: HarnessConfig,
        runtime: AgentHarnessRuntime,
        checkpointer: LangGraphCheckpointer | None = None,
    ) -> None:
        self.config = config
        self.runtime = runtime
        self.checkpointer = checkpointer

    # -- interface ----------------------------------------------------------
    def run_research_task(self, task_request: TaskRequest) -> TaskResult:
        return self.runtime.run_task(task_request)

    def resume_task(self, thread_id: str) -> TaskResult:
        return self.runtime.resume_task(thread_id)

    def cancel_task(self, thread_id: str, *, reason: str = "operator cancelled") -> TaskStatusView:
        return self.runtime.cancel_task(thread_id, reason=reason)

    def get_task_status(self, thread_id: str) -> TaskStatusView:
        return self.runtime.get_task_status(thread_id)

    def stream_events(
        self, thread_id: str, *, after_sequence: int = 0, wait_seconds: float = 0.0
    ) -> Iterator[HarnessEvent]:
        return self.runtime.stream_events(
            thread_id, after_sequence=after_sequence, wait_seconds=wait_seconds
        )

    # -- introspection ------------------------------------------------------
    def delegate(self, parent_thread_id: str, task_request: TaskRequest) -> TaskResult:
        return self.runtime.delegate(parent_thread_id, task_request)

    def capabilities(self) -> dict[str, Any]:
        """Honest capability report: what exists, what is configured, what is not."""
        adapter_available, adapter_reason = self.runtime.adapter.available()
        config = self.config
        roles: dict[str, Any] = {}
        router = ModelRouter(config)
        for role in AgentRole:
            try:
                selection = config.selection_for(role)
            except HarnessConfigurationError:
                roles[role.value] = {"configured": False, "reason": "role not configured"}
                continue
            decision = router.route(
                role,
                context=RoutingContext(preferred_label=selection.label),
            )
            roles[role.value] = {
                "configured": True,
                "alias": selection.label,
                "available": selection.available,
                "availability_reason": selection.availability_reason,
                "routable": decision.routed,
                "route_summary": decision.summary(),
            }
        return {
            "enabled": config.enabled,
            "engine": config.engine,
            "adapter_available": adapter_available,
            "adapter_reason": adapter_reason,
            "roles": roles,
            "roles_configured": sorted(config.roles),
            "limits": config.limits.model_dump(mode="json"),
            "routing_policy": config.routing.model_dump(mode="json"),
            "checkpoint": {
                "ledger_backend": (
                    self.runtime.checkpoint_store.backend
                    if self.runtime.checkpoint_store is not None
                    else "none"
                ),
                "langgraph": (
                    self.checkpointer.describe() if self.checkpointer is not None else "none"
                ),
            },
            "telemetry": {
                "tracer": self.runtime.recorder.tracer.describe(),
                "sinks": len(self.runtime.recorder._sinks),  # noqa: SLF001 - read-only report
            },
            "providers": [provider.describe() for provider in config.providers],
            "verified_offline": [
                "configuration validation (no network)",
                "routing decisions and rationale",
                "budgets, deadline, cancellation, retries, delegation depth",
                "ledger checkpoints and resume",
            ],
            "unverified": [
                "any live provider response",
                "declared model capabilities (configuration, not measurement)",
            ],
        }

    def close(self) -> None:
        self.runtime.close()

    def __enter__(self) -> AgentHarness:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _resolve_adapter(
    config: HarnessConfig,
    *,
    checkpointer: LangGraphCheckpointer | None,
    fake_models: dict[str, ChatModel],
    system_prompt: str,
) -> AgentAdapter:
    if config.engine == "fake":
        return FakeAgentAdapter()
    if config.engine == "deep_agents":
        adapter = DeepAgentsAdapter(
            config=config,
            checkpointer=checkpointer,
            fake_models=fake_models,
            system_prompt=system_prompt,
        )
        available, reason = adapter.available()
        if not available:
            return UnavailableAdapter("deep_agents", reason)
        return adapter
    return UnavailableAdapter("none", "agent engine disabled (engine='none')")


def create_harness(
    config: HarnessConfig | None = None,
    dependencies: HarnessDependencies | None = None,
) -> AgentHarness:
    """Build a harness. Validates configuration only — no network calls."""
    if config is None or dependencies is None:
        from enzyme_x.config import get_settings

        settings = dependencies.settings if dependencies is not None else None
        settings = settings or get_settings()
        config = config or HarnessConfig.from_settings(settings)
        if dependencies is None:
            from enzyme_x.database.session import create_engine_and_sessionmaker

            _engine, session_factory = create_engine_and_sessionmaker(settings)
            dependencies = HarnessDependencies(session_factory=session_factory, settings=settings)

    if not config.providers and config.engine != "fake":
        raise HarnessConfigurationError(
            "no providers configured; set ENZYME_X_AGENT_HARNESS_PROVIDERS "
            "or use engine='fake' for offline runs"
        )

    default_dir = _default_checkpoint_dir(config, dependencies)
    store = dependencies.checkpoint_store
    checkpointer = dependencies.checkpointer
    if store is None or checkpointer is None:
        resolved_store, resolved_saver = resolve_checkpoint_store(config, default_dir=default_dir)
        store = store or resolved_store
        checkpointer = checkpointer or resolved_saver

    recorder = dependencies.recorder
    if recorder is None:
        tracer = build_tracer(config.telemetry)
        recorder = EventRecorder(tracer=tracer, sinks=dependencies.event_sinks, logger_=None)

    adapter = dependencies.adapter or _resolve_adapter(
        config,
        checkpointer=checkpointer,
        fake_models=dependencies.fake_models,
        system_prompt=dependencies.system_prompt,
    )

    runtime = AgentHarnessRuntime(
        config,
        session_factory=dependencies.session_factory,
        settings=dependencies.settings,
        adapter=adapter,
        checkpoint_store=store,
        checkpointer=checkpointer,
        recorder=recorder,
        fake_models=dependencies.fake_models,
        system_prompt=dependencies.system_prompt,
        clock=dependencies.clock or __import__("time").monotonic,
        backoff_sleep=dependencies.backoff_sleep or __import__("time").sleep,
    )
    return AgentHarness(config=config, runtime=runtime, checkpointer=checkpointer)


def _default_checkpoint_dir(config: HarnessConfig, dependencies: HarnessDependencies) -> Path:
    if config.checkpoint_dir:
        return Path(config.checkpoint_dir)
    settings = dependencies.settings
    if settings is not None and hasattr(settings, "resolved_agent_harness_checkpoint_dir"):
        return Path(settings.resolved_agent_harness_checkpoint_dir)
    return Path("data") / "derived" / "harness" / "agent"


# ---------------------------------------------------------------------------
# process-default helpers (convenience; explicit harnesses are preferred)
# ---------------------------------------------------------------------------
_default_lock = threading.Lock()
_default_harness: AgentHarness | None = None


def get_default_harness() -> AgentHarness:
    global _default_harness
    with _default_lock:
        if _default_harness is None:
            _default_harness = create_harness()
        return _default_harness


def reset_default_harness() -> None:
    global _default_harness
    with _default_lock:
        if _default_harness is not None:
            _default_harness.close()
        _default_harness = None


def run_research_task(task_request: TaskRequest) -> TaskResult:
    return get_default_harness().run_research_task(task_request)


def resume_task(thread_id: str) -> TaskResult:
    return get_default_harness().resume_task(thread_id)


def cancel_task(thread_id: str, *, reason: str = "operator cancelled") -> TaskStatusView:
    return get_default_harness().cancel_task(thread_id, reason=reason)


def get_task_status(thread_id: str) -> TaskStatusView:
    return get_default_harness().get_task_status(thread_id)


def stream_events(
    thread_id: str, *, after_sequence: int = 0, wait_seconds: float = 0.0
) -> Iterator[HarnessEvent]:
    return get_default_harness().stream_events(
        thread_id, after_sequence=after_sequence, wait_seconds=wait_seconds
    )


__all__ = [
    "AgentHarness",
    "HarnessDependencies",
    "UnavailableAdapter",
    "cancel_task",
    "create_harness",
    "get_default_harness",
    "get_task_status",
    "reset_default_harness",
    "resume_task",
    "run_research_task",
    "stream_events",
]
