"""LLM provider abstraction (Phase 4 §4).

Model-independent by construction:

- ``DeterministicProvider`` — no LLM; agents use deterministic logic.
  Default whenever no endpoint/model is configured. The platform is fully
  functional in this mode.
- ``OpenAICompatibleProvider`` — any OpenAI-compatible chat endpoint
  (Ollama, vLLM, llama.cpp, …) via httpx; no paid API required, no model
  name hardcoded anywhere.
- ``FakeProvider`` — scripted replies for deterministic CI/tests.

Per-agent assignment comes from session config (``research_models``
shape): providers by name, agents mapped to providers. API keys are used
only for the Authorization header and are never recorded in executions,
events, or logs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from enzyme_x.config import Settings


class ProviderUnavailable(RuntimeError):
    """Raised when a provider cannot serve a completion."""


@dataclass
class CompletionResult:
    data: dict[str, Any]
    model_id: str | None = None
    model_revision: str | None = None
    endpoint_id: str | None = None
    token_usage: dict[str, Any] = field(default_factory=dict)
    runtime_ms: int | None = None
    raw_text: str | None = None


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    available: bool
    model_id: str | None

    def complete_json(self, *, system: str, user: str, timeout: float = 120.0) -> CompletionResult:
        """Return parsed JSON content from the model (or raise)."""
        ...


class DeterministicProvider:
    """No-LLM provider: agents fall back to deterministic implementations."""

    name = "deterministic"
    available = False
    model_id: str | None = None

    def complete_json(self, *, system: str, user: str, timeout: float = 120.0) -> CompletionResult:
        raise ProviderUnavailable("deterministic provider: LLM not configured")


class OpenAICompatibleProvider:
    """OpenAI-compatible chat completions client (sync httpx)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 120.0,
        name: str = "openai_compatible",
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model_id: str | None = model
        self.api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.timeout = float(timeout)
        self.available = bool(base_url and model)

    @property
    def endpoint_id(self) -> str:
        # Host/path only — never credentials.
        return self.base_url

    def complete_json(
        self, *, system: str, user: str, timeout: float | None = None
    ) -> CompletionResult:
        import httpx

        if not self.available:
            raise ProviderUnavailable("openai-compatible provider not configured")
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
        }
        started = time.monotonic()
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=timeout if timeout is not None else self.timeout,
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderUnavailable(f"provider request failed: {exc}") from exc
        runtime_ms = int((time.monotonic() - started) * 1000)
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailable("provider response had no message content") from exc
        try:
            data = json.loads(content)
        except (TypeError, ValueError) as exc:
            raise ProviderUnavailable("provider content was not valid JSON") from exc
        if not isinstance(data, dict):
            raise ProviderUnavailable("provider JSON content was not an object")
        return CompletionResult(
            data=data,
            model_id=str(body.get("model") or self.model_id),
            model_revision=body.get("model_revision"),
            endpoint_id=self.endpoint_id,
            token_usage=dict(body.get("usage") or {}),
            runtime_ms=runtime_ms,
            raw_text=content if isinstance(content, str) else None,
        )


class FakeProvider:
    """Scripted provider for deterministic tests.

    ``replies`` maps role-agnostic call keys to response dicts; ``handler``
    (callable(system, user) -> dict) takes precedence when given.
    """

    def __init__(
        self,
        replies: dict[str, Any] | None = None,
        *,
        handler: Any = None,
        model_id: str = "fake-model-v0",
        name: str = "fake",
    ) -> None:
        self.name = name
        self.available = True
        self.model_id: str | None = model_id
        self.replies = dict(replies or {})
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, user: str, timeout: float = 120.0) -> CompletionResult:
        self.calls.append({"system": system, "user": user})
        if self.handler is not None:
            data = self.handler(system, user)
            return CompletionResult(
                data=dict(data), model_id=self.model_id, endpoint_id="fake://local"
            )
        # Default scripted reply keyed by any matching substring, else {}.
        for key, value in self.replies.items():
            if key in user or key in system:
                return CompletionResult(
                    data=dict(value), model_id=self.model_id, endpoint_id="fake://local"
                )
        raise ProviderUnavailable("fake provider: no scripted reply matched")


class ProviderRegistry:
    """Resolves per-agent providers from session research_models config."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.config = config or {}
        self.settings = settings
        self._providers: dict[str, LLMProvider] = {}
        self.enabled = bool(self.config.get("enabled", False))

    def _build(self, name: str, spec: dict[str, Any]) -> LLMProvider:
        provider_type = str(spec.get("type") or "openai_compatible")
        if provider_type == "deterministic":
            return DeterministicProvider()
        if provider_type == "fake":
            return FakeProvider(name=name)
        return OpenAICompatibleProvider(
            base_url=str(spec.get("base_url") or ""),
            model=str(spec.get("model") or ""),
            api_key=spec.get("api_key"),
            timeout=float(spec.get("timeout") or 120.0),
            name=name,
        )

    def provider_for(self, role: str) -> LLMProvider:
        if not self.enabled:
            return DeterministicProvider()
        agents = self.config.get("agents") or {}
        providers = self.config.get("providers") or {}
        provider_name = str(agents.get(role) or "local")
        if provider_name in self._providers:
            return self._providers[provider_name]
        spec = providers.get(provider_name)
        if spec is None:
            # Fall back to platform llm_* settings via providers.local default.
            provider: LLMProvider = self._from_settings(provider_name)
        else:
            provider = self._build(provider_name, dict(spec))
        self._providers[provider_name] = provider
        return provider

    def _from_settings(self, name: str) -> LLMProvider:
        settings = self.settings
        if settings is None or not settings.llm_enabled:
            return DeterministicProvider()
        return OpenAICompatibleProvider(
            base_url=str(settings.llm_base_url or ""),
            model=str(settings.llm_model or ""),
            api_key=settings.llm_api_key,
            extra_headers=settings.llm_headers(),
            timeout=float(settings.request_timeout),
            name=name,
        )

    def describe(self) -> dict[str, Any]:
        """Config summary safe to persist (no secrets)."""
        agents = dict(self.config.get("agents") or {})
        return {
            "enabled": self.enabled,
            "providers": sorted((self.config.get("providers") or {}).keys()),
            "agents": agents,
            "llm_calls_budget": (self.config.get("execution") or {}).get("maximum_llm_calls"),
        }
