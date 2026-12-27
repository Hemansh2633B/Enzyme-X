"""Model adapter layer: protocols, offline fakes, provider builders.

Importing this module must not import any optional SDK (LangChain, Deep Agents,
provider clients). SDK imports happen inside builder functions so the core
install stays free of them.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any, Protocol, runtime_checkable

from enzyme_x.agent_harness.config import HarnessConfig, ProviderSpec
from enzyme_x.agent_harness.exceptions import (
    HarnessConfigurationError,
    HarnessDependencyMissing,
)
from enzyme_x.agent_harness.schemas import (
    ChatMessage,
    ModelRequest,
    ModelResponse,
    ModelSelection,
)


@runtime_checkable
class ChatModel(Protocol):
    """Minimal chat interface the runtime needs. Implementations may wrap SDKs."""

    name: str

    def invoke(self, request: ModelRequest) -> ModelResponse:
        """Return one completion or raise."""
        ...

    def stream(self, request: ModelRequest) -> Iterator[ModelResponse]:
        """Yield incremental completions (may yield once)."""
        ...


class FakeChatModel:
    """Deterministic offline model: no network, no SDK, fully scripted.

    Script entries are ``ModelResponse``-like dicts or ``Exception`` instances.
    Every call is recorded so tests can assert call counts and prompts.
    """

    def __init__(
        self,
        *,
        name: str = "fake",
        script: Sequence[Any] | None = None,
        default_text: str = "fake response",
        latency_seconds: float = 0.0,
        stream_chunks: bool = False,
    ) -> None:
        self.name = name
        self._script: list[Any] = list(script or [])
        self.default_text = default_text
        self.latency_seconds = latency_seconds
        self.stream_chunks = stream_chunks
        self._lock = threading.Lock()
        self.requests: list[ModelRequest] = []
        self.calls: int = 0

    # -- scripting ----------------------------------------------------------
    def queue(self, *entries: Any) -> None:
        with self._lock:
            self._script.extend(entries)

    def _next(self, request: ModelRequest) -> ModelResponse:
        if self.latency_seconds:
            time.sleep(self.latency_seconds)
        with self._lock:
            self.calls += 1
            self.requests.append(request)
            entry = self._script.pop(0) if self._script else None
        if isinstance(entry, BaseException):
            raise entry
        if isinstance(entry, ModelResponse):
            return entry
        if isinstance(entry, dict):
            return ModelResponse.model_validate({"model_id": self.name, **entry})
        if isinstance(entry, str):
            return ModelResponse(text=entry, model_id=self.name)
        return ModelResponse(text=self.default_text, model_id=self.name)

    # -- protocol -----------------------------------------------------------
    def invoke(self, request: ModelRequest) -> ModelResponse:
        return self._next(request)

    def stream(self, request: ModelRequest) -> Iterator[ModelResponse]:
        response = self._next(request)
        if not self.stream_chunks:
            yield response
            return
        words = response.text.split(" ")
        for index, word in enumerate(words):
            suffix = "" if index == len(words) - 1 else " "
            yield ModelResponse(
                text=word + suffix,
                model_id=response.model_id,
                input_tokens=response.input_tokens if index == 0 else 0,
                output_tokens=max(1, len(word) // 4) if response.output_tokens else 0,
                finish_reason="stop" if index == len(words) - 1 else "partial",
            )


class DeterministicChatModel:
    """No-model adapter: always raises so callers use deterministic EGIR paths."""

    name = "deterministic"

    def invoke(self, request: ModelRequest) -> ModelResponse:
        raise HarnessConfigurationError(
            "deterministic provider cannot serve model calls; "
            "use the EGIR deterministic workflow instead"
        )

    def stream(self, request: ModelRequest) -> Iterator[ModelResponse]:
        yield from ()
        self.invoke(request)


class HttpChatModel:
    """OpenAI-compatible chat-completions client (core ``httpx`` only)."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        extra_headers: dict[str, str] | None = None,
        temperature: float = 0.0,
        structured_output: bool = False,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.extra_headers = dict(extra_headers or {})
        self.temperature = temperature
        self.structured_output = structured_output

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _payload(self, request: ModelRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature if request.temperature else self.temperature,
        }
        max_tokens = request.max_output_tokens
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if self.structured_output:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def invoke(self, request: ModelRequest) -> ModelResponse:
        import httpx

        url = f"{self.base_url}/chat/completions"
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, json=self._payload(request), headers=self._headers())
            response.raise_for_status()
            data = response.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        return ModelResponse(
            text=str(message.get("content") or ""),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            model_id=str(data.get("model") or self.model_id),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )

    def stream(self, request: ModelRequest) -> Iterator[ModelResponse]:
        # Streaming is opt-in; fall back to one chunk when the endpoint's SSE
        # framing is not known to be compatible. Honest, not silent: the
        # adapter reports a single ``finish_reason=stop`` chunk.
        yield self.invoke(request)


def _provider_headers(provider: ProviderSpec) -> dict[str, str]:
    """Headers from *names* only; values are read at call time, never logged."""
    raw = os.environ.get("ENZYME_X_AGENT_HARNESS_PROVIDER_HEADERS", "").strip()
    if not raw:
        return {}
    import json

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HarnessConfigurationError(
            "ENZYME_X_AGENT_HARNESS_PROVIDER_HEADERS must be valid JSON"
        ) from exc
    if not isinstance(parsed, dict):
        raise HarnessConfigurationError("provider headers must be a JSON object")
    headers = {str(key): str(value) for key, value in parsed.items()}
    if provider.name in headers:
        # Per-provider override is not supported; keep the mapping explicit.
        raise HarnessConfigurationError("provider header mapping must not be nested per provider")
    return headers


def build_chat_model(
    selection: ModelSelection,
    provider: ProviderSpec,
    *,
    config: HarnessConfig | None = None,
    fake_models: dict[str, FakeChatModel] | None = None,
    temperature: float = 0.0,
    max_output_tokens: int | None = None,
) -> ChatModel:
    """Build a chat model for a routed selection (no network I/O).

    ``fake_models`` lets tests inject scripted fakes keyed by ``provider:alias``.
    """
    if fake_models and selection.label in fake_models:
        return fake_models[selection.label]
    if provider.kind == "fake":
        return FakeChatModel(name=selection.label)
    if provider.kind == "deterministic":
        return DeterministicChatModel()
    if provider.kind == "openai_compatible":
        base_url = provider.base_url()
        if not base_url:
            raise HarnessConfigurationError(
                f"provider {provider.name!r}: {provider.base_url_env or 'base_url'} is not set"
            )
        api_key = os.environ.get(provider.api_key_env) if provider.api_key_env else None
        return HttpChatModel(
            name=selection.label,
            base_url=base_url,
            model_id=selection.model_id or selection.model_alias,
            api_key=api_key,
            timeout_seconds=provider.timeout_seconds,
            extra_headers=_provider_headers(provider),
            temperature=temperature,
            structured_output=bool(selection.capabilities.supports_structured_output),
        )
    if provider.kind == "native":
        return _build_native_model(
            selection,
            provider,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    raise HarnessConfigurationError(f"unsupported provider kind {provider.kind!r}")


def _build_native_model(
    selection: ModelSelection,
    provider: ProviderSpec,
    *,
    temperature: float,
    max_output_tokens: int | None,
) -> ChatModel:
    """Native provider adapters, imported lazily so core installs skip them."""
    package = provider.native_package or ""
    model_id = selection.model_id or selection.model_alias
    if package == "langchain_openai":
        try:
            from langchain_openai import ChatOpenAI
        except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
            raise HarnessDependencyMissing(
                "langchain-openai", detail="install the 'agents-openai' extra"
            ) from exc
        model: Any = ChatOpenAI(
            model=model_id,
            temperature=temperature,
            max_tokens=max_output_tokens,
            timeout=provider.timeout_seconds,
        )
        return LangChainChatModel(name=selection.label, model=model)
    if package == "langchain_anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
            raise HarnessDependencyMissing(
                "langchain-anthropic", detail="install the 'agents-anthropic' extra"
            ) from exc
        anthropic_kwargs: dict[str, Any] = {
            "model_name": model_id,
            "temperature": temperature,
            "timeout": provider.timeout_seconds,
        }
        if max_output_tokens:
            anthropic_kwargs["max_tokens"] = max_output_tokens
        model = ChatAnthropic(**anthropic_kwargs)
        return LangChainChatModel(name=selection.label, model=model)
    raise HarnessConfigurationError(
        f"native provider package {package!r} is not supported by this build"
    )


class LangChainChatModel:
    """Adapter from a LangChain ``BaseChatModel`` to :class:`ChatModel`."""

    def __init__(self, *, name: str, model: Any) -> None:
        self.name = name
        self._model = model

    def invoke(self, request: ModelRequest) -> ModelResponse:
        messages = _langchain_messages(request.messages)
        result = self._model.invoke(messages)
        text = getattr(result, "content", "")
        if isinstance(text, list):
            text = "".join(str(part) for part in text)
        usage = getattr(result, "usage_metadata", None) or {}
        return ModelResponse(
            text=str(text),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            model_id=getattr(result, "name", None) or self.name,
            finish_reason=str(
                (getattr(result, "response_metadata", {}) or {}).get("finish_reason") or "stop"
            ),
        )

    def stream(self, request: ModelRequest) -> Iterator[ModelResponse]:
        yield self.invoke(request)


def _langchain_messages(messages: Sequence[ChatMessage]) -> list[Any]:
    try:
        from langchain_core.messages import (
            AIMessage,
            BaseMessage,
            HumanMessage,
            SystemMessage,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise HarnessDependencyMissing(
            "langchain-core", detail="install the 'agents' extra"
        ) from exc
    mapping: dict[str, type[BaseMessage]] = {
        "system": SystemMessage,
        "user": HumanMessage,
        "assistant": AIMessage,
    }
    return [mapping[message.role](content=message.content) for message in messages]


def langchain_fake_model(
    *,
    text: str = "fake langchain response",
    tool_calls: Sequence[dict[str, Any]] | None = None,
    calls_before_final: int = 1,
) -> Any:
    """Build a LangChain ``BaseChatModel`` fake (imports LangChain lazily)."""
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from pydantic import Field
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise HarnessDependencyMissing(
            "langchain-core", detail="install the 'agents' extra"
        ) from exc

    class FakeLangChainChatModel(BaseChatModel):
        """Deterministic LangChain chat model used by the Deep Agents adapter."""

        model_name: str = "fake-langchain-model"
        calls: int = 0
        seen_prompts: list[Any] = Field(default_factory=list)
        bound_tools: list[list[str]] = Field(default_factory=list)

        @property
        def _llm_type(self) -> str:
            return "enzyme_x_agent_harness_fake"

        def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            """Deep Agents binds its (empty) tool surface; record and accept."""
            names = [getattr(tool, "name", str(tool)) for tool in tools]
            self.bound_tools.append(names)
            return self

        def _get_ls_params(self, stop: Any = None, **kwargs: Any) -> Any:
            return {"ls_provider": "enzyme_x_fake", "ls_model_name": self.model_name}

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            self.seen_prompts.append(list(messages))
            if tool_calls and self.calls <= calls_before_final:
                message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": call.get("name", "noop"),
                            "args": call.get("args", {}),
                            "id": call.get("id", f"call-{self.calls}"),
                        }
                        for call in tool_calls
                    ],
                )
            else:
                message = AIMessage(content=text)
            return ChatResult(generations=[ChatGeneration(message=message)])

    return FakeLangChainChatModel()


__all__ = [
    "ChatModel",
    "DeterministicChatModel",
    "FakeChatModel",
    "HttpChatModel",
    "LangChainChatModel",
    "build_chat_model",
    "langchain_fake_model",
]
