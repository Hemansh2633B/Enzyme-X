"""Bounded agent runtime: budgets, deadlines, retries, cancellation, checkpoints.

The runtime executes one *task* at a time on a worker thread pool. It owns no
science: it prepares bounded context, routes a model, calls an adapter, meters
usage, checkpoints execution state and records events. Whatever the agent
returns is a proposal for EGIR to judge.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from enzyme_x.agent_harness.checkpoints import (
    CheckpointRecord,
    CheckpointStore,
    LangGraphCheckpointer,
    decode_thread_id,
    encode_thread_id,
)
from enzyme_x.agent_harness.config import HarnessConfig, ProviderSpec, RoleConfig
from enzyme_x.agent_harness.context import (
    bounded_json,
    compose_system_prompt,
    compose_task_messages,
)
from enzyme_x.agent_harness.exceptions import (
    AdapterExecutionError,
    AgentHarnessError,
    BudgetExceeded,
    DeadlineExceeded,
    DelegationDepthExceeded,
    HarnessNotConfigured,
    InvalidTaskTransition,
    RoutingError,
    TaskCancelled,
    TaskNotFound,
)
from enzyme_x.agent_harness.models import ChatModel, build_chat_model
from enzyme_x.agent_harness.routing import ModelRouter, RoutingContext
from enzyme_x.agent_harness.schemas import (
    AdapterChunk,
    AdapterOutcome,
    AgentRole,
    BudgetSnapshot,
    ChatMessage,
    CheckpointIdentity,
    EventType,
    HarnessEvent,
    ModelRequest,
    ModelSelection,
    RouteDecision,
    TaskRequest,
    TaskResult,
    TaskStatus,
    TaskStatusView,
    UsageReport,
)
from enzyme_x.agent_harness.telemetry import EventRecorder
from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.agent_harness_models import AgentHarnessTask
from enzyme_x.database.research_models import ResearchIteration, ResearchSession
from enzyme_x.harness.serialization import sanitize_payload, to_jsonable

logger = logging.getLogger("enzyme_x.agent_harness.runtime")


# ---------------------------------------------------------------------------
# tokens, meters, envelope
# ---------------------------------------------------------------------------
class CancelToken:
    """Cooperative cancellation flag shared with adapters."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: str = ""

    def cancel(self, reason: str = "cancelled") -> None:
        self.reason = reason
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)


class UsageMeter:
    """Thread-safe budget meter. Every limit is checked *before* it is spent."""

    def __init__(self, limits: Any, *, start: float) -> None:
        self.limits = limits
        self.start = start
        self._usage = UsageReport()
        self._lock = threading.Lock()

    @property
    def usage(self) -> UsageReport:
        with self._lock:
            return self._usage.model_copy()

    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.start)

    # -- model calls --------------------------------------------------------
    def reserve_model_call(self, *, estimated_tokens: int = 0) -> None:
        with self._lock:
            if self._usage.model_calls + 1 > self.limits.max_model_calls:
                raise BudgetExceeded(
                    "max_model_calls",
                    limit=self.limits.max_model_calls,
                    used=self._usage.model_calls,
                )
            if self._usage.total_tokens + estimated_tokens > self.limits.max_tokens:
                raise BudgetExceeded(
                    "max_tokens", limit=self.limits.max_tokens, used=self._usage.total_tokens
                )
            if self.limits.max_cost_usd is not None and (
                self._usage.cost_usd > self.limits.max_cost_usd
            ):
                raise BudgetExceeded(
                    "max_cost_usd",
                    limit=self.limits.max_cost_usd,
                    used=round(self._usage.cost_usd, 6),
                )

    def record_model_call(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float | None = None,
    ) -> None:
        with self._lock:
            self._usage.model_calls += 1
            self._usage.input_tokens += max(0, int(input_tokens))
            self._usage.output_tokens += max(0, int(output_tokens))
            if cost_usd is None:
                self._usage.cost_unknown_calls += 1
            else:
                self._usage.cost_usd += max(0.0, float(cost_usd))
            if self._usage.total_tokens > self.limits.max_tokens:
                raise BudgetExceeded(
                    "max_tokens", limit=self.limits.max_tokens, used=self._usage.total_tokens
                )
            if (
                self.limits.max_cost_usd is not None
                and self._usage.cost_usd > self.limits.max_cost_usd
            ):
                raise BudgetExceeded(
                    "max_cost_usd",
                    limit=self.limits.max_cost_usd,
                    used=round(self._usage.cost_usd, 6),
                )

    def record_tool_call(self, count: int = 1) -> None:
        with self._lock:
            if self._usage.tool_calls + count > self.limits.max_tool_calls:
                raise BudgetExceeded(
                    "max_tool_calls",
                    limit=self.limits.max_tool_calls,
                    used=self._usage.tool_calls,
                )
            self._usage.tool_calls += count

    def record_retry(self) -> None:
        with self._lock:
            self._usage.retries += 1

    def record_delegation(self) -> None:
        with self._lock:
            self._usage.delegated_tasks += 1

    def finish(self) -> UsageReport:
        with self._lock:
            self._usage.wall_seconds = round(self.elapsed(), 3)
            return self._usage.model_copy()


@dataclass
class TaskEnvelope:
    """Everything an adapter may use for one invocation. No secrets inside."""

    task_id: str
    thread_id: str
    request: TaskRequest
    role: AgentRole
    selection: ModelSelection
    provider: ProviderSpec
    role_config: RoleConfig
    messages: list[ChatMessage]
    limits: Any
    budget: BudgetSnapshot
    meter: UsageMeter
    cancel: CancelToken
    deadline: float
    checkpointer: LangGraphCheckpointer | None = None
    resumed: bool = False
    adapter_state: dict[str, Any] = field(default_factory=dict)
    emit: Callable[..., None] = lambda *a, **k: None

    # -- guards -------------------------------------------------------------
    def check(self) -> None:
        if self.cancel.cancelled:
            raise TaskCancelled(self.cancel.reason or "task cancelled")
        if time.monotonic() > self.deadline:
            raise DeadlineExceeded("task wall-clock budget exhausted")

    def sleep(self, seconds: float, *, step: float = 0.01) -> None:
        """Cancellable, deadline-aware sleep (adapters must use this)."""
        remaining = min(seconds, max(0.0, self.deadline - time.monotonic()))
        end = time.monotonic() + remaining
        while True:
            self.check()
            left = end - time.monotonic()
            if left <= 0:
                return
            self.cancel.wait(min(step, left))


@runtime_checkable
class AgentAdapter(Protocol):
    """Adapter boundary. Deep Agents lives behind this; so do the fakes."""

    engine: str

    def available(self) -> tuple[bool, str]: ...

    def invoke(self, envelope: TaskEnvelope) -> AdapterOutcome: ...

    def stream(self, envelope: TaskEnvelope) -> Iterator[AdapterChunk]: ...


# ---------------------------------------------------------------------------
# offline fake adapter
# ---------------------------------------------------------------------------
@dataclass
class FakeStep:
    """One scripted adapter behaviour (offline tests)."""

    text: str = "fake agent result"
    model_calls: int = 1
    input_tokens: int = 10
    output_tokens: int = 5
    cost_per_call_usd: float | None = None
    tool_calls: int = 0
    delay_seconds: float = 0.0
    pause: bool = False
    pause_reason: str | None = None
    raise_exc: BaseException | None = None


class FakeAgentAdapter:
    """Deterministic offline adapter: scripted, cancellable, no SDK imports."""

    engine = "fake"

    def __init__(
        self,
        *,
        script: Sequence[FakeStep] | None = None,
        default_text: str = "fake agent result",
        concurrent_probe: Callable[[], None] | None = None,
    ) -> None:
        self._script = list(script or [])
        self.default_text = default_text
        self.concurrent_probe = concurrent_probe
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def queue(self, *steps: FakeStep) -> None:
        with self._lock:
            self._script.extend(steps)

    def available(self) -> tuple[bool, str]:
        return True, "offline fake adapter (no network, no SDK)"

    def _next(self) -> FakeStep:
        with self._lock:
            if self._script:
                return self._script.pop(0)
        return FakeStep(text=self.default_text)

    def invoke(self, envelope: TaskEnvelope) -> AdapterOutcome:
        envelope.check()
        if self.concurrent_probe is not None:
            self.concurrent_probe()
        step = self._next()
        with self._lock:
            self.calls.append(
                {
                    "thread_id": envelope.thread_id,
                    "role": envelope.role.value,
                    "resumed": envelope.resumed,
                    "adapter_state": dict(envelope.adapter_state),
                    "messages": len(envelope.messages),
                }
            )
        if step.delay_seconds:
            envelope.sleep(step.delay_seconds)
        envelope.check()
        if step.raise_exc is not None:
            raise step.raise_exc
        for _ in range(step.model_calls):
            envelope.meter.reserve_model_call(estimated_tokens=step.input_tokens)
            envelope.meter.record_model_call(
                input_tokens=step.input_tokens,
                output_tokens=step.output_tokens,
                cost_usd=step.cost_per_call_usd,
            )
            envelope.emit(EventType.MODEL_CALL_FINISHED, message="fake model call")
        if step.tool_calls:
            envelope.meter.record_tool_call(step.tool_calls)
            envelope.emit(
                EventType.TOOL_CALL, message="fake tool calls", payload={"count": step.tool_calls}
            )
        usage = envelope.meter.usage
        return AdapterOutcome(
            text=step.text,
            usage=usage,
            paused=step.pause,
            pause_reason=step.pause_reason,
            # Execution state only: outputs live in the task result, never in
            # checkpoints (which must stay free of scientific content).
            adapter_state={"step_index": len(self.calls)},
            limitations=[],
        )

    def stream(self, envelope: TaskEnvelope) -> Iterator[AdapterChunk]:
        outcome = self.invoke(envelope)
        for word in outcome.text.split(" "):
            yield AdapterChunk(text=word + " ")
        yield AdapterChunk(event=EventType.MODEL_CALL_FINISHED, payload={"paused": outcome.paused})


# ---------------------------------------------------------------------------
# Deep Agents adapter (optional SDKs imported lazily)
# ---------------------------------------------------------------------------
class DeepAgentsAdapter:
    """Deep Agents + LangGraph behind the adapter boundary.

    Constraints (documented, enforced here rather than by prompt):
    no tools, no subagents, in-memory backend, deny-all filesystem permissions,
    explicit model, recursion limited by the runtime's budget.
    """

    engine = "deep_agents"

    def __init__(
        self,
        *,
        config: HarnessConfig,
        checkpointer: LangGraphCheckpointer | None,
        fake_models: dict[str, ChatModel] | None = None,
        system_prompt: str = "",
    ) -> None:
        self.config = config
        self.checkpointer = checkpointer
        self.fake_models = dict(fake_models or {})
        self.system_prompt = system_prompt
        self._graphs: dict[str, Any] = {}
        self._lock = threading.Lock()

    def available(self) -> tuple[bool, str]:
        import importlib.util

        def _installed(package: str) -> bool:
            try:
                return importlib.util.find_spec(package) is not None
            except (ImportError, ValueError):
                # A hostile/broken meta-path finder raises instead of returning
                # None; treat that exactly like "not installed".
                return False

        missing = [
            package
            for package in ("deepagents", "langgraph", "langchain_core")
            if not _installed(package)
        ]
        if missing:
            return False, "missing optional packages: " + ", ".join(missing)
        return True, "deepagents adapter available"

    def _chat_model(self, envelope: TaskEnvelope) -> Any:
        model = build_chat_model(
            envelope.selection,
            envelope.provider,
            config=self.config,
            fake_models=self.fake_models,  # type: ignore[arg-type]
            temperature=envelope.role_config.temperature,
            max_output_tokens=envelope.role_config.max_output_tokens,
        )
        return _as_langchain_model(model, name=envelope.selection.label)

    def _graph(self, envelope: TaskEnvelope) -> Any:
        from deepagents import FilesystemPermission, create_deep_agent

        # ``StateBackend`` lives under ``deepagents.backends`` in 0.7.x; importing
        # it from its own module keeps the adapter stable across re-exports.
        from deepagents.backends import StateBackend

        key = (
            f"{envelope.role.value}|{envelope.selection.label}|{envelope.messages[0].content[:400]}"
        )
        with self._lock:
            cached = self._graphs.get(key)
            if cached is not None:
                return cached
        saver = self.checkpointer.saver() if self.checkpointer is not None else None
        graph = create_deep_agent(
            model=self._chat_model(envelope),
            tools=[],
            system_prompt=self.system_prompt,
            backend=StateBackend(),
            permissions=[
                FilesystemPermission(operations=["read", "write"], paths=["/"], mode="deny")
            ],
            checkpointer=saver,
            name="enzyme_x_agent_harness",
        )
        with self._lock:
            self._graphs[key] = graph
        return graph

    def _config(self, envelope: TaskEnvelope) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": envelope.thread_id},
            "recursion_limit": max(6, int(envelope.limits.max_model_calls) * 2 + 4),
            "run_name": f"agent_harness:{envelope.role.value}",
            "tags": ["enzyme_x", "agent_harness", envelope.role.value],
        }

    def invoke(self, envelope: TaskEnvelope) -> AdapterOutcome:
        envelope.check()
        graph = self._graph(envelope)
        config = self._config(envelope)
        user_text = envelope.messages[-1].content
        if envelope.resumed:
            result = graph.invoke(None, config=config)
        else:
            result = graph.invoke(
                {"messages": [{"role": "user", "content": user_text}]}, config=config
            )
        text, usage = _extract_result(result)
        return AdapterOutcome(
            text=text,
            usage=usage,
            checkpoint_id=self._checkpoint_id(graph, config),
            adapter_state={"messages": len(result.get("messages", [])) if result else 0},
            limitations=[] if usage.model_calls else ["adapter did not report token usage"],
        )

    def stream(self, envelope: TaskEnvelope) -> Iterator[AdapterChunk]:
        from enzyme_x.agent_harness.exceptions import AdapterExecutionError as _AEE

        try:
            graph = self._graph(envelope)
            config = self._config(envelope)
            user_text = envelope.messages[-1].content
            for chunk in graph.stream(
                {"messages": [{"role": "user", "content": user_text}]},
                config=config,
                stream_mode=["updates"],
            ):
                envelope.check()
                yield AdapterChunk(
                    text="", event=EventType.MODEL_CALL_FINISHED, payload={"chunk": _short(chunk)}
                )
        except AgentHarnessError:
            raise
        except Exception as exc:  # pragma: no cover - SDK-specific
            raise _AEE(f"deep agents stream failed: {exc}") from exc

    @staticmethod
    def _checkpoint_id(graph: Any, config: dict[str, Any]) -> str | None:
        try:
            snapshot = graph.get_state(config)
        except Exception:  # pragma: no cover - SDK-specific
            return None
        return (getattr(snapshot, "config", {}) or {}).get("configurable", {}).get("checkpoint_id")


def _short(value: Any, limit: int = 400) -> Any:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _extract_result(result: Any) -> tuple[str, UsageReport]:
    usage = UsageReport()
    text = ""
    messages = []
    if isinstance(result, dict):
        messages = list(result.get("messages") or [])
    for message in messages:
        content = getattr(message, "content", "")
        if isinstance(content, list):
            content = "".join(str(part) for part in content)
        if str(getattr(message, "type", "")) == "ai" or message.__class__.__name__ == "AIMessage":
            text = str(content)
        metadata = getattr(message, "usage_metadata", None) or {}
        usage.input_tokens += int(metadata.get("input_tokens") or 0)
        usage.output_tokens += int(metadata.get("output_tokens") or 0)
    if messages:
        usage.model_calls = sum(
            1
            for message in messages
            if message.__class__.__name__ in {"AIMessage", "AIMessageChunk"}
        )
        usage.cost_unknown_calls = usage.model_calls
    return text, usage


def _as_langchain_model(model: Any, *, name: str) -> Any:
    """Wrap our ChatModel protocol into a LangChain ``BaseChatModel`` if needed.

    ``model`` is ``Any`` because mypy treats a protocol and ``BaseChatModel`` as
    disjoint for ``isinstance`` narrowing; the runtime check is the real guard.
    """
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        from enzyme_x.agent_harness.exceptions import HarnessDependencyMissing

        raise HarnessDependencyMissing(
            "langchain-core", detail="install the 'agents' extra"
        ) from exc
    # ``BaseChatModel`` already satisfies the protocol; otherwise wrap it.
    if isinstance(model, BaseChatModel):
        return model
    return _wrap_chat_model(model, name=name)


def _wrap_chat_model(inner_model: Any, *, name: str) -> Any:
    """Build the wrapper class outside the isinstance narrowing above."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class _ProtocolChatModel(BaseChatModel):
        inner: Any = None
        model_name: str = "wrapped"

        @property
        def _llm_type(self) -> str:
            return "enzyme_x_wrapped"

        def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            # Tools are out of scope for Milestone 1: the runtime exposes none,
            # and binding is a no-op so the SDK's middleware chain still works.
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            request = ModelRequest(
                messages=[
                    ChatMessage(role=_role_of(message), content=_content_of(message))
                    for message in messages
                ]
            )
            response = self.inner.invoke(request)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content=response.text),
                        generation_info={"finish_reason": response.finish_reason},
                    )
                ]
            )

    return _ProtocolChatModel(inner=inner_model, model_name=name)


def _role_of(message: Any) -> str:
    kind = str(getattr(message, "type", "user"))
    return {"human": "user", "ai": "assistant", "system": "system"}.get(kind, "user")


def _content_of(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(str(part) for part in content)
    return str(content)


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------
class AgentHarnessRuntime:
    """Bounded executor for agent tasks attached to EGIR sessions."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        session_factory: sessionmaker[Session],
        settings: Any = None,
        adapter: AgentAdapter | None = None,
        checkpoint_store: CheckpointStore | None = None,
        checkpointer: LangGraphCheckpointer | None = None,
        recorder: EventRecorder | None = None,
        fake_models: dict[str, ChatModel] | None = None,
        system_prompt: str = "",
        clock: Callable[[], float] = time.monotonic,
        backoff_sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.session_factory = session_factory
        self.settings = settings
        self.clock = clock
        self.backoff_sleep = backoff_sleep
        self.recorder = recorder or EventRecorder()
        self.router = ModelRouter(config)
        self.checkpoint_store = checkpoint_store
        self.checkpointer = checkpointer
        self.system_prompt = compose_system_prompt(
            base_prompt=system_prompt, extra=config.system_prompt_extra
        )
        self.adapter: AgentAdapter = adapter or DeepAgentsAdapter(
            config=config,
            checkpointer=checkpointer,
            fake_models=fake_models,
            system_prompt=self.system_prompt,
        )
        self._executor = ThreadPoolExecutor(
            max_workers=config.limits.max_workers, thread_name_prefix="agent-harness"
        )
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._active: dict[str, CancelToken] = {}
        self._session_deadlines: dict[str, float] = {}
        self._closed = False

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self.checkpointer is not None:
            self.checkpointer.close()
        if self.checkpoint_store is not None:
            self.checkpoint_store.close()

    def __enter__(self) -> AgentHarnessRuntime:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- public interface ---------------------------------------------------
    def run_task(self, request: TaskRequest) -> TaskResult:
        self._ensure_enabled()
        self._validate_payload(request)
        identity = CheckpointIdentity(
            session_id=request.session_id,
            task_id=_new_task_id(),
            iteration_id=request.iteration_id,
        )
        thread_id = encode_thread_id(identity)
        depth = self._delegation_depth(request.parent_thread_id)
        if depth > self.config.limits.max_delegation_depth:
            raise DelegationDepthExceeded(
                f"delegation depth {depth} exceeds limit {self.config.limits.max_delegation_depth}"
            )
        with self._db() as db:
            self._require_session(db, request.session_id, request.iteration_id)
            if db.execute(
                select(AgentHarnessTask).where(AgentHarnessTask.thread_id == thread_id)
            ).scalar_one_or_none():
                raise InvalidTaskTransition(f"thread {thread_id!r} already exists; use resume_task")
            route = self._route(request, db=db, depth=depth)
            row = AgentHarnessTask(
                id=identity.task_id,
                thread_id=thread_id,
                session_id=request.session_id,
                iteration_id=request.iteration_id,
                research_task_id=request.research_task_id,
                parent_thread_id=request.parent_thread_id,
                role=request.role.value,
                task_type=request.task_type,
                status=TaskStatus.PENDING.value,
                engine=self.adapter.engine,
                objective=request.objective[:2000],
                payload_keys=sorted(request.payload.keys()),
                route=route.model_dump(mode="json"),
                usage=UsageReport().model_dump(mode="json"),
                checkpoints=[],
                adapter_state={},
                events=[],
                attempts=0,
                delegation_depth=depth,
                actor=request.actor,
                correlation_id=request.correlation_id,
            )
            db.add(row)
            db.commit()
        self._event(
            EventType.TASK_CREATED,
            task_id=identity.task_id,
            thread_id=thread_id,
            role=request.role,
            message=f"created ({depth=})",
            payload={"task_type": request.task_type, "engine": self.adapter.engine},
        )
        self._event(
            EventType.ROUTE_DECIDED,
            task_id=identity.task_id,
            thread_id=thread_id,
            role=request.role,
            message=route.summary(),
            payload={"rationale": route.rationale, "rejected": route.rejected},
        )
        return self._execute(request, identity, route, resumed=False)

    def resume_task(self, thread_id: str) -> TaskResult:
        self._ensure_enabled()
        identity = decode_thread_id(thread_id)
        with self._db() as db:
            row = self._require_row(db, thread_id)
            status = TaskStatus(row.status)
            if not status.resumable:
                raise InvalidTaskTransition(
                    f"task {thread_id!r} is {status.value}; only "
                    "paused/failed/timed_out/budget_exhausted tasks can be resumed"
                )
            request = TaskRequest(
                session_id=row.session_id,
                iteration_id=row.iteration_id,
                research_task_id=row.research_task_id,
                parent_thread_id=row.parent_thread_id,
                objective=row.objective,
                task_type=row.task_type,
                payload={},
                role=AgentRole(row.role),
                actor=row.actor,
                correlation_id=row.correlation_id,
            )
            route = RouteDecision.model_validate(row.route) if row.route else None
            if route is None or route.selected is None or not self._still_routable(route):
                route = self._route(request, db=db, depth=row.delegation_depth)
            row.status = TaskStatus.PENDING.value
            db.commit()
        self._event(
            EventType.TASK_RESUMED,
            task_id=identity.task_id,
            thread_id=thread_id,
            role=request.role,
            message="resume requested",
            payload={"previous_status": status.value},
        )
        return self._execute(request, identity, route, resumed=True)

    def cancel_task(self, thread_id: str, *, reason: str = "operator cancelled") -> TaskStatusView:
        identity = decode_thread_id(thread_id)
        with self._locks_guard:
            token = self._active.get(thread_id)
        if token is not None:
            token.cancel(reason)
        with self._db() as db:
            row = self._require_row(db, thread_id)
            status = TaskStatus(row.status)
            if row.status == TaskStatus.CANCELLED.value:
                return self._view(row)
            if status.terminal:
                raise InvalidTaskTransition(f"task {thread_id!r} is already {status.value}")
            row.status = TaskStatus.CANCELLED.value
            row.error = reason[:500]
            row.error_class = TaskCancelled.__name__
            row.finished_at = _utcnow()
            db.commit()
            view = self._view(row)
        self._event(
            EventType.CANCELLED,
            task_id=identity.task_id,
            thread_id=thread_id,
            message=reason[:200],
        )
        return view

    def get_task_status(self, thread_id: str) -> TaskStatusView:
        with self._db() as db:
            row = self._require_row(db, thread_id)
            return self._view(row)

    def stream_events(
        self, thread_id: str, *, after_sequence: int = 0, wait_seconds: float = 0.0
    ) -> Iterator[HarnessEvent]:
        """Replay recorded events; optionally follow a running task briefly."""
        yield from self.recorder.stream(thread_id, after_sequence=after_sequence)
        deadline = time.monotonic() + max(0.0, wait_seconds)
        last = self.recorder.last_sequence(thread_id)
        while time.monotonic() < deadline:
            time.sleep(0.02)
            new_events = [
                event
                for event in self.recorder.stream(thread_id, after_sequence=last)
                if event.sequence > after_sequence
            ]
            for event in new_events:
                last = max(last, event.sequence)
                yield event
            try:
                with self._db() as db:
                    status = TaskStatus(self._require_row(db, thread_id).status)
            except (TaskNotFound, ValueError):
                return
            if status.terminal or status is TaskStatus.PAUSED:
                return

    def delegate(self, parent_thread_id: str, request: TaskRequest) -> TaskResult:
        """Run a child task with depth enforcement (worker delegation)."""
        parent = self.get_task_status(parent_thread_id)
        child_request = request.model_copy(
            update={
                "parent_thread_id": parent_thread_id,
                "session_id": parent.session_id,
                "iteration_id": parent.iteration_id,
            }
        )
        return self.run_task(child_request)

    # -- execution ----------------------------------------------------------
    def _execute(
        self,
        request: TaskRequest,
        identity: CheckpointIdentity,
        route: RouteDecision,
        *,
        resumed: bool,
    ) -> TaskResult:
        thread_id = identity.thread_id()
        selection = route.selected
        if selection is None:
            return self._finish_unrouted(request, identity, route)

        role_config = self.config.role_config(request.role)
        provider = self.config.provider(selection.provider)
        lock = self._lock_for(thread_id)
        if not lock.acquire(blocking=False):
            raise InvalidTaskTransition(f"task {thread_id!r} is already running")
        token = CancelToken()
        with self._locks_guard:
            self._active[thread_id] = token
        start = self.clock()
        meter = UsageMeter(self.config.limits, start=start)
        deadline = min(
            start + self.config.limits.task_wall_clock_seconds,
            self._session_deadline(request.session_id, now=start),
        )
        self._set_running(thread_id, resumed=resumed)
        self._event(
            EventType.TASK_STARTED,
            task_id=identity.task_id,
            thread_id=thread_id,
            role=request.role,
            message=f"executing via {self.adapter.engine}",
            payload={"resumed": resumed, "deadline_seconds": round(deadline - start, 3)},
        )
        attempts = 0
        outcome: AdapterOutcome | None = None
        failure: AgentHarnessError | None = None
        adapter_state: dict[str, Any] = self._adapter_state(thread_id)
        while True:
            attempts += 1
            envelope = self._envelope(
                request=request,
                identity=identity,
                selection=selection,
                provider=provider,
                role_config=role_config,
                meter=meter,
                token=token,
                deadline=deadline,
                resumed=resumed and attempts == 1,
                adapter_state=adapter_state,
            )
            try:
                outcome = self._invoke_with_timeout(envelope, deadline=deadline)
                failure = None
                break
            except (TaskCancelled, DeadlineExceeded, BudgetExceeded) as exc:
                failure = exc
                break
            except AdapterExecutionError as exc:
                failure = exc
                if attempts > self.config.limits.max_retries:
                    break
                delay = self._backoff_delay(attempts)
                meter.record_retry()
                self._event(
                    EventType.RETRY_SCHEDULED,
                    task_id=identity.task_id,
                    thread_id=thread_id,
                    role=request.role,
                    severity="warning",
                    message=f"retry {attempts} after {delay:.2f}s",
                    payload={"error_class": exc.__class__.__name__, "attempt": attempts},
                )
                if self.backoff_sleep is time.sleep:
                    cancelled = token.wait(delay)
                else:
                    self.backoff_sleep(delay)
                    cancelled = token.cancelled
                if cancelled:
                    failure = TaskCancelled(token.reason or "cancelled during retry backoff")
                    break

        usage = meter.finish()
        with self._locks_guard:
            self._active.pop(thread_id, None)
        try:
            result = self._finalise(
                request=request,
                identity=identity,
                route=route,
                outcome=outcome,
                failure=failure,
                usage=usage,
                attempts=attempts,
                resumed=resumed,
            )
        finally:
            lock.release()
        return result

    def _invoke_with_timeout(self, envelope: TaskEnvelope, *, deadline: float) -> AdapterOutcome:
        remaining = max(0.0, deadline - time.monotonic())
        if remaining <= 0:
            raise DeadlineExceeded("no time remaining before the deadline")
        future: Future[AdapterOutcome] = self._executor.submit(self.adapter.invoke, envelope)
        try:
            return future.result(timeout=remaining)
        except TimeoutError as exc:
            envelope.cancel.cancel("task deadline exceeded")
            future.cancel()
            # The worker thread may still be blocked inside a provider call;
            # this is a documented limitation of a synchronous SDK.
            raise DeadlineExceeded("task wall-clock budget exhausted") from exc
        except AgentHarnessError:
            raise
        except Exception as exc:
            raise AdapterExecutionError(f"{self.adapter.engine} adapter failed: {exc}") from exc

    def _finalise(
        self,
        *,
        request: TaskRequest,
        identity: CheckpointIdentity,
        route: RouteDecision,
        outcome: AdapterOutcome | None,
        failure: AgentHarnessError | None,
        usage: UsageReport,
        attempts: int,
        resumed: bool,
    ) -> TaskResult:
        thread_id = identity.thread_id()
        status: TaskStatus
        error: str | None = None
        error_class: str | None = None
        text: str | None = None
        limitations: list[str] = []
        checkpoint_ids: list[str] = []
        adapter_state: dict[str, Any] = {}

        if failure is None and outcome is not None:
            status = TaskStatus.PAUSED if outcome.paused else TaskStatus.COMPLETED
            text = _bounded_output(outcome.text, self.config.limits.max_artifact_bytes)
            limitations = list(outcome.limitations)
            adapter_state = dict(outcome.adapter_state)
            if outcome.checkpoint_id:
                checkpoint_ids.append(outcome.checkpoint_id)
        else:
            assert failure is not None
            text = outcome.text if outcome is not None else None
            error = _safe_error(failure)
            error_class = failure.__class__.__name__
            status = _status_for(failure)

        ledger_record = self._save_ledger(
            identity=identity,
            status=status,
            usage=usage,
            request=request,
            adapter_state=adapter_state,
            error=error,
        )
        if ledger_record is not None and self.checkpoint_store is not None:
            checkpoint_ids.extend(
                record.checkpoint_id for record in self.checkpoint_store.versions(thread_id)
            )
        if self.checkpointer is not None:
            try:
                checkpoint_ids.extend(
                    checkpoint_id
                    for checkpoint_id, _thread in self.checkpointer.checkpoint_ids(thread_id)
                )
            except AgentHarnessError:  # pragma: no cover - defensive
                limitations.append("langgraph checkpoint listing failed")

        with self._db() as db:
            row = self._require_row(db, thread_id)
            row.status = status.value
            row.usage = usage.model_dump(mode="json")
            row.checkpoints = _unique(checkpoint_ids)
            row.adapter_state = sanitize_payload(to_jsonable(adapter_state))
            row.attempts = attempts
            row.error = error
            row.error_class = error_class
            row.wall_seconds = usage.wall_seconds
            if status is not TaskStatus.PAUSED:
                row.finished_at = _utcnow()
            db.commit()

        event_type = {
            TaskStatus.COMPLETED: EventType.TASK_COMPLETED,
            TaskStatus.PAUSED: EventType.TASK_PAUSED,
            TaskStatus.CANCELLED: EventType.CANCELLED,
            TaskStatus.TIMED_OUT: EventType.TIMED_OUT,
            TaskStatus.BUDGET_EXHAUSTED: EventType.BUDGET_EXHAUSTED,
        }.get(status, EventType.TASK_FAILED)
        self._event(
            event_type,
            task_id=identity.task_id,
            thread_id=thread_id,
            role=request.role,
            severity="info" if status in {TaskStatus.COMPLETED, TaskStatus.PAUSED} else "warning",
            message=error or status.value,
            payload={
                "usage": usage.model_dump(mode="json"),
                "attempts": attempts,
                "checkpoints": _unique(checkpoint_ids)[-3:],
            },
        )
        return TaskResult(
            task_id=identity.task_id,
            thread_id=thread_id,
            status=status,
            role=request.role,
            route=route,
            output=text,
            limitations=limitations,
            usage=usage,
            checkpoint_ids=_unique(checkpoint_ids),
            error=error,
            error_class=error_class,
            resumed=resumed,
        )

    def _finish_unrouted(
        self, request: TaskRequest, identity: CheckpointIdentity, route: RouteDecision
    ) -> TaskResult:
        error = f"no eligible model for role {request.role.value}"
        with self._db() as db:
            row = self._require_row(db, identity.thread_id())
            row.status = TaskStatus.FAILED.value
            row.error = error
            row.error_class = RoutingError.__name__
            row.finished_at = _utcnow()
            db.commit()
        self._event(
            EventType.TASK_FAILED,
            task_id=identity.task_id,
            thread_id=identity.thread_id(),
            role=request.role,
            severity="error",
            message=error,
            payload={"rationale": route.rationale},
        )
        raise RoutingError(f"{error}: " + "; ".join(route.rationale[-2:] or ["no candidates"]))

    # -- helpers ------------------------------------------------------------
    def _ensure_enabled(self) -> None:
        if not self.config.enabled:
            raise HarnessNotConfigured(
                "agent harness is disabled; set ENZYME_X_AGENT_HARNESS_ENABLED=true"
            )
        available, reason = self.adapter.available()
        if not available:
            raise HarnessNotConfigured(f"agent adapter unavailable: {reason}")

    def _validate_payload(self, request: TaskRequest) -> None:
        _payload, truncated, original = bounded_json(
            request.payload, self.config.limits.max_payload_bytes
        )
        if truncated:
            raise AgentHarnessError(
                f"task payload is {original} bytes; limit is {self.config.limits.max_payload_bytes}"
            )

    def _still_routable(self, route: RouteDecision) -> bool:
        """A resumed task must not keep executing on a now-unavailable alias."""
        selection = route.selected
        if selection is None:
            return False
        try:
            current = self.config.selection_for(selection.role)
        except AgentHarnessError:
            return False
        return current.label == selection.label and current.available

    def _delegation_depth(self, parent_thread_id: str | None) -> int:
        depth = 0
        current = parent_thread_id
        seen: set[str] = set()
        while current:
            if current in seen:
                raise DelegationDepthExceeded("delegation chain contains a cycle")
            seen.add(current)
            with self._db() as db:
                row = db.execute(
                    select(AgentHarnessTask).where(AgentHarnessTask.thread_id == current)
                ).scalar_one_or_none()
            if row is None:
                raise TaskNotFound(f"parent thread {current!r} not found")
            depth = max(depth, int(row.delegation_depth) + 1)
            current = row.parent_thread_id
        return depth

    def _route(self, request: TaskRequest, *, db: Session, depth: int) -> RouteDecision:
        from enzyme_x.agent_harness.exceptions import HarnessConfigurationError

        try:
            preferred_label = self.config.role_config(request.role).label
        except HarnessConfigurationError:
            return RouteDecision(
                role=request.role,
                selected=None,
                rationale=[f"no configuration for agent role {request.role.value!r}"],
            )
        requirement = self.router.requirement_for(request.role)
        usage = UsageReport()
        budget = BudgetSnapshot.from_limits(
            self.config.limits,
            usage,
            remaining=self.config.limits.task_wall_clock_seconds,
        )
        context = RoutingContext(budget=budget, preferred_label=preferred_label)
        route = self.router.route(request.role, requirement, context=context)
        if route.selected is None:
            self._event(
                EventType.ROUTE_DECIDED,
                task_id="pending",
                thread_id=f"unrouted:{request.session_id}",
                role=request.role,
                severity="error",
                message=route.summary(),
                payload={"rationale": route.rationale, "rejected": route.rejected},
            )
        return route

    def _envelope(
        self,
        *,
        request: TaskRequest,
        identity: CheckpointIdentity,
        selection: ModelSelection,
        provider: ProviderSpec,
        role_config: RoleConfig,
        meter: UsageMeter,
        token: CancelToken,
        deadline: float,
        resumed: bool,
        adapter_state: dict[str, Any],
    ) -> TaskEnvelope:
        messages = compose_task_messages(
            request,
            system_prompt=self.system_prompt,
            max_context_bytes=self.config.limits.max_context_bytes,
        )
        usage = meter.usage
        budget = BudgetSnapshot.from_limits(
            self.config.limits, usage, remaining=max(0.0, deadline - time.monotonic())
        )

        def _emit(event_type: EventType, *, message: str = "", payload: Any = None) -> None:
            self._event(
                event_type,
                task_id=identity.task_id,
                thread_id=identity.thread_id(),
                role=request.role,
                message=message,
                payload=payload or {},
            )

        return TaskEnvelope(
            task_id=identity.task_id,
            thread_id=identity.thread_id(),
            request=request,
            role=request.role,
            selection=selection,
            provider=provider,
            role_config=role_config,
            messages=messages,
            limits=self.config.limits,
            budget=budget,
            meter=meter,
            cancel=token,
            deadline=deadline,
            checkpointer=self.checkpointer,
            resumed=resumed,
            adapter_state=sanitize_payload(to_jsonable(adapter_state)),
            emit=_emit,
        )

    def _save_ledger(
        self,
        *,
        identity: CheckpointIdentity,
        status: TaskStatus,
        usage: UsageReport,
        request: TaskRequest,
        adapter_state: dict[str, Any],
        error: str | None,
    ) -> CheckpointRecord | None:
        if self.checkpoint_store is None:
            return None
        try:
            record = self.checkpoint_store.save(
                identity.thread_id(),
                {
                    "status": status.value,
                    "usage": usage.model_dump(mode="json"),
                    "adapter_state": sanitize_payload(to_jsonable(adapter_state)),
                    "error": error,
                },
                metadata={
                    "session_id": identity.session_id,
                    "iteration_id": identity.iteration_id,
                    "task_id": identity.task_id,
                    "task_type": request.task_type,
                },
            )
        except AgentHarnessError as exc:
            self._event(
                EventType.CHECKPOINT_SAVED,
                task_id=identity.task_id,
                thread_id=identity.thread_id(),
                severity="warning",
                message=f"checkpoint failed: {_safe_error(exc)}",
            )
            return None
        self._event(
            EventType.CHECKPOINT_SAVED,
            task_id=identity.task_id,
            thread_id=identity.thread_id(),
            message=f"saved {record.checkpoint_id}",
            payload={"checkpoint_id": record.checkpoint_id, "sequence": record.sequence},
        )
        return record

    def _adapter_state(self, thread_id: str) -> dict[str, Any]:
        with self._db() as db:
            row = db.execute(
                select(AgentHarnessTask).where(AgentHarnessTask.thread_id == thread_id)
            ).scalar_one_or_none()
            return dict(row.adapter_state or {}) if row else {}

    def _session_deadline(self, session_id: str, *, now: float) -> float:
        with self._locks_guard:
            deadline = self._session_deadlines.get(session_id)
            if deadline is None:
                deadline = now + self.config.limits.session_wall_clock_seconds
                self._session_deadlines[session_id] = deadline
            return deadline

    def _set_running(self, thread_id: str, *, resumed: bool) -> None:
        with self._db() as db:
            row = self._require_row(db, thread_id)
            row.status = TaskStatus.RUNNING.value
            row.started_at = row.started_at or _utcnow()
            row.finished_at = None
            row.error = None
            row.error_class = None
            row.engine = self.adapter.engine
            if resumed:
                row.attempts = 0
            db.commit()

    def _backoff_delay(self, attempt: int) -> float:
        base = self.config.limits.retry_base_delay_seconds
        cap = self.config.limits.max_retry_delay_seconds
        delay = min(cap, base * (2 ** max(0, attempt - 1)))
        jitter = random.uniform(0, delay * 0.25) if delay else 0.0
        return min(cap, delay + jitter)

    def _lock_for(self, thread_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[thread_id] = lock
            return lock

    def _event(
        self,
        event_type: EventType,
        *,
        task_id: str,
        thread_id: str,
        role: AgentRole | None = None,
        message: str = "",
        payload: Any = None,
        severity: str = "info",
    ) -> None:
        event = self.recorder.emit(
            event_type,
            task_id=task_id,
            thread_id=thread_id,
            message=message,
            payload=payload or {},
            role=role,
            severity=severity,
        )
        # Bounded per-task event history is persisted on the row for auditing;
        # the ledger stays unchanged (events are not execution state).
        with self._db() as db:
            row = db.execute(
                select(AgentHarnessTask).where(AgentHarnessTask.thread_id == thread_id)
            ).scalar_one_or_none()
            if row is None:
                return
            history = list(row.events or [])
            history.append(event.model_dump(mode="json"))
            row.events = history[-self.config.limits.max_events_per_task :]
            db.commit()

    # -- db helpers ---------------------------------------------------------
    def _db(self) -> _SessionScope:
        return _SessionScope(self.session_factory)

    def _require_session(
        self, db: Session, session_id: str, iteration_id: str | None
    ) -> ResearchSession:
        session = db.get(ResearchSession, session_id)
        if session is None:
            raise NotFoundError("research session", session_id)
        if iteration_id is not None:
            iteration = db.get(ResearchIteration, iteration_id)
            if iteration is None or iteration.session_id != session_id:
                raise NotFoundError("research iteration", iteration_id)
        return session

    def _require_row(self, db: Session, thread_id: str) -> AgentHarnessTask:
        row = db.execute(
            select(AgentHarnessTask).where(AgentHarnessTask.thread_id == thread_id)
        ).scalar_one_or_none()
        if row is None:
            raise TaskNotFound(f"no harness task for thread {thread_id!r}")
        return row

    def _view(self, row: AgentHarnessTask) -> TaskStatusView:
        route = RouteDecision.model_validate(row.route) if row.route else None
        return TaskStatusView(
            task_id=row.id,
            thread_id=row.thread_id,
            session_id=row.session_id,
            iteration_id=row.iteration_id,
            research_task_id=row.research_task_id,
            parent_thread_id=row.parent_thread_id,
            role=AgentRole(row.role),
            task_type=row.task_type,
            status=TaskStatus(row.status),
            objective=row.objective,
            engine=row.engine,
            route=route,
            usage=UsageReport.model_validate(row.usage or {}),
            checkpoint_ids=list(row.checkpoints or []),
            last_event_sequence=self.recorder.last_sequence(row.thread_id),
            error=row.error,
            error_class=row.error_class,
            delegation_depth=row.delegation_depth,
            created_at=row.created_at,
            started_at=row.started_at,
            finished_at=row.finished_at,
        )


class _SessionScope:
    """Context manager that always closes the session (rollback on error)."""

    def __init__(self, factory: sessionmaker[Session]) -> None:
        self._factory = factory
        self._session: Session | None = None

    def __enter__(self) -> Session:
        self._session = self._factory()
        return self._session

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        assert self._session is not None
        try:
            if exc_type is not None:
                self._session.rollback()
        finally:
            self._session.close()
            self._session = None


def _new_task_id() -> str:
    import uuid

    return str(uuid.uuid4())


def _utcnow() -> Any:
    from datetime import datetime

    return datetime.now(UTC)


def _status_for(exc: AgentHarnessError) -> TaskStatus:
    if isinstance(exc, TaskCancelled):
        return TaskStatus.CANCELLED
    if isinstance(exc, DeadlineExceeded):
        return TaskStatus.TIMED_OUT
    if isinstance(exc, BudgetExceeded):
        return TaskStatus.BUDGET_EXHAUSTED
    return TaskStatus.FAILED


def _safe_error(exc: BaseException) -> str:
    from enzyme_x.agent_harness.context import redact_text

    return redact_text(f"{exc.__class__.__name__}: {exc}")[:600]


def _bounded_output(text: str | None, max_bytes: int) -> str | None:
    if text is None:
        return None
    from enzyme_x.agent_harness.context import redact_text, truncate_text

    return truncate_text(redact_text(text), max_bytes)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


__all__ = [
    "AgentAdapter",
    "AgentHarnessRuntime",
    "CancelToken",
    "DeepAgentsAdapter",
    "FakeAgentAdapter",
    "FakeStep",
    "TaskEnvelope",
    "UsageMeter",
]
