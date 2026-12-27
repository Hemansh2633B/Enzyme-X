"""Configuration models for the optional agent harness.

Provider and model *identifiers are configuration*, not code: nothing in this
package knows a model name. Aliases are resolved from settings
(``ENZYME_X_AGENT_HARNESS_PROVIDERS`` / ``..._MODELS``) or from an explicit
:class:`HarnessConfig` passed by tests and operators.

Validation is static: it checks structure, alias references and budget sanity
with **no network I/O**. Whether a provider actually hosts an alias is unknown
and reported as such.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from enzyme_x.agent_harness.exceptions import HarnessConfigurationError
from enzyme_x.agent_harness.schemas import (
    AgentRole,
    CapabilitySet,
    ModelSelection,
    StrictModel,
)

EngineName = Literal["deep_agents", "fake", "none"]
ProviderKind = Literal["openai_compatible", "fake", "deterministic", "native"]
CheckpointBackend = Literal["auto", "memory", "sqlite"]
TelemetryMode = Literal["events", "events+otel", "off"]

_SECRET_KEY_MARKERS = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "authorization",
    "bearer",
)


def _looks_secret(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in _SECRET_KEY_MARKERS)


class ProviderSpec(StrictModel):
    """A provider adapter declaration. Credentials are env-var **names** only."""

    name: str = Field(min_length=1, max_length=64)
    kind: ProviderKind = "openai_compatible"
    base_url_env: str | None = Field(default=None, max_length=100)
    api_key_env: str | None = Field(default=None, max_length=100)
    organization_env: str | None = Field(default=None, max_length=100)
    timeout_seconds: float = Field(default=120.0, gt=0.0, le=1800.0)
    native_package: str | None = Field(default=None, max_length=100)
    enabled: bool = True
    notes: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _reject_inline_secrets(self) -> ProviderSpec:
        for field_name in self.model_fields_set:
            # ``*_env`` fields hold environment-variable *names*, not values.
            if field_name.endswith("_env"):
                continue
            if _looks_secret(field_name):
                raise ValueError(
                    f"provider field {field_name!r} looks like a secret; "
                    "store an environment-variable name instead"
                )
        if self.api_key_env and self.api_key_env.isdigit():
            raise ValueError("api_key_env must be an env var name, not a key")
        return self

    def base_url(self) -> str | None:
        if not self.base_url_env:
            return None
        value = os.environ.get(self.base_url_env, "").strip()
        return value or None

    def api_key_present(self) -> bool:
        """Boolean-only check; the value never leaves the environment."""
        return bool(self.api_key_env and os.environ.get(self.api_key_env))

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "base_url_configured": bool(self.base_url()),
            "api_key_env": self.api_key_env,
            "api_key_present": self.api_key_present(),
            "timeout_seconds": self.timeout_seconds,
            "native_package": self.native_package,
            "enabled": self.enabled,
        }


class ModelAliasSpec(StrictModel):
    """One provider + alias + declared capabilities."""

    provider: str = Field(min_length=1, max_length=64)
    alias: str = Field(min_length=1, max_length=100)
    model_id: str | None = Field(default=None, max_length=200)
    capabilities: CapabilitySet = Field(default_factory=CapabilitySet)
    enabled: bool = True
    notes: str = Field(default="", max_length=500)

    @field_validator("model_id")
    @classmethod
    def _model_id_not_literal_key(cls, value: str | None) -> str | None:
        if value is not None and value.strip() == "":
            raise ValueError("model_id must be omitted or non-empty")
        return value


class RoleConfig(StrictModel):
    """Which alias serves a role, plus role-level generation settings."""

    provider: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=100)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=1)
    require_critic_independence: bool = True

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


class RuntimeLimits(StrictModel):
    """Hard bounds for one runtime. All values are ceilings, never targets."""

    max_workers: int = Field(default=2, ge=1, le=32)
    task_wall_clock_seconds: float = Field(default=300.0, gt=0.0, le=86400.0)
    session_wall_clock_seconds: float = Field(default=1800.0, gt=0.0, le=604800.0)
    max_tool_calls: int = Field(default=20, ge=0, le=10000)
    max_delegation_depth: int = Field(default=2, ge=0, le=10)
    max_model_calls: int = Field(default=30, ge=0, le=10000)
    max_tokens: int = Field(default=200_000, ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    max_retry_delay_seconds: float = Field(default=8.0, ge=0.0, le=120.0)
    max_context_bytes: int = Field(default=200_000, ge=1024, le=50_000_000)
    max_artifact_bytes: int = Field(default=1_000_000, ge=1024, le=100_000_000)
    max_payload_bytes: int = Field(default=100_000, ge=1024, le=10_000_000)
    max_events_per_task: int = Field(default=200, ge=10, le=10_000)
    max_stream_events: int = Field(default=1000, ge=1, le=100_000)

    @model_validator(mode="after")
    def _check_delays(self) -> RuntimeLimits:
        if self.max_retry_delay_seconds < self.retry_base_delay_seconds:
            raise ValueError("max_retry_delay_seconds must be >= retry_base_delay_seconds")
        if self.task_wall_clock_seconds > self.session_wall_clock_seconds:
            raise ValueError("task_wall_clock_seconds cannot exceed session_wall_clock_seconds")
        return self


class RoutingPolicy(StrictModel):
    """Operator policy consulted by the router."""

    supports_tools: bool = False
    supports_structured_output: bool = False
    min_context_tokens: int | None = Field(default=None, ge=1)
    allow_fake_models: bool = False
    require_critic_independence: bool = True
    prefer_lowest_cost: bool = True
    allowed_providers: list[str] = Field(default_factory=list)
    max_cost_per_call_usd: float | None = Field(default=None, ge=0.0)


class TelemetryConfig(StrictModel):
    mode: TelemetryMode = "events"
    service_name: str = "enzyme-x-agent-harness"
    otel_endpoint_env: str | None = Field(default="OTEL_EXPORTER_OTLP_ENDPOINT", max_length=100)
    emit_payload_keys: list[str] = Field(
        default_factory=lambda: [
            "task_id",
            "thread_id",
            "role",
            "provider",
            "model_alias",
            "status",
            "sequence",
        ]
    )


class HarnessConfig(StrictModel):
    """Complete, validated harness configuration."""

    enabled: bool = False
    engine: EngineName = "deep_agents"
    providers: list[ProviderSpec] = Field(default_factory=list)
    models: list[ModelAliasSpec] = Field(default_factory=list)
    roles: dict[str, RoleConfig] = Field(default_factory=dict)
    limits: RuntimeLimits = Field(default_factory=RuntimeLimits)
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    checkpoint_backend: CheckpointBackend = "auto"
    checkpoint_dir: Path | None = None
    system_prompt_extra: str = Field(default="", max_length=4000)

    # -- validation ---------------------------------------------------------
    @field_validator("roles")
    @classmethod
    def _known_roles(cls, value: dict[str, RoleConfig]) -> dict[str, RoleConfig]:
        allowed = {role.value for role in AgentRole}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown agent role(s): {unknown}; allowed: {sorted(allowed)}")
        return value

    @model_validator(mode="after")
    def _check_references(self) -> HarnessConfig:
        provider_names = {provider.name for provider in self.providers}
        duplicates = len(provider_names) != len(self.providers)
        if duplicates:
            raise ValueError("duplicate provider names in configuration")
        alias_keys: set[tuple[str, str]] = set()
        for model in self.models:
            if model.provider not in provider_names:
                raise ValueError(
                    f"model alias {model.alias!r} references unknown provider {model.provider!r}"
                )
            key = (model.provider, model.alias)
            if key in alias_keys:
                raise ValueError(f"duplicate model alias {model.provider}:{model.alias}")
            alias_keys.add(key)
        for role, role_config in self.roles.items():
            if (role_config.provider, role_config.model) not in alias_keys:
                raise ValueError(
                    f"role {role!r} references undeclared alias "
                    f"{role_config.provider}:{role_config.model}"
                )
        if self.enabled and "supervisor" not in self.roles:
            raise ValueError("an enabled harness requires a 'supervisor' role")
        return self

    # -- helpers ------------------------------------------------------------
    def provider(self, name: str) -> ProviderSpec:
        for provider in self.providers:
            if provider.name == name:
                return provider
        raise HarnessConfigurationError(f"unknown provider alias {name!r}")

    def role_config(self, role: AgentRole) -> RoleConfig:
        config = self.roles.get(role.value)
        if config is None:
            raise HarnessConfigurationError(f"no configuration for agent role {role.value!r}")
        return config

    def selection_for(self, role: AgentRole) -> ModelSelection:
        role_config = self.role_config(role)
        provider = self.provider(role_config.provider)
        model = next(
            (
                candidate
                for candidate in self.models
                if candidate.provider == role_config.provider
                and candidate.alias == role_config.model
            ),
            None,
        )
        if model is None:  # pragma: no cover - guarded by validation
            raise HarnessConfigurationError(f"undeclared alias {role_config.label}")
        available, reason = self._availability(provider, model)
        return ModelSelection(
            role=role,
            provider=provider.name,
            model_alias=model.alias,
            model_id=model.model_id,
            capabilities=model.capabilities,
            available=available,
            availability_reason=reason,
            is_fake=provider.kind in {"fake", "deterministic"},
        )

    def _availability(self, provider: ProviderSpec, model: ModelAliasSpec) -> tuple[bool, str]:
        if not self.enabled:
            return False, "harness disabled (ENZYME_X_AGENT_HARNESS_ENABLED=false)"
        if not provider.enabled:
            return False, f"provider {provider.name!r} disabled in configuration"
        if not model.enabled:
            return False, f"alias {provider.name}:{model.alias} disabled in configuration"
        if provider.kind == "fake":
            return True, "fake provider (offline; no network)"
        if provider.kind == "deterministic":
            return True, "deterministic provider (no model call)"
        if provider.kind == "openai_compatible":
            if not provider.base_url():
                return False, f"{provider.base_url_env or 'base_url'} is not set"
            if provider.api_key_env and not provider.api_key_present():
                return False, f"{provider.api_key_env} is not set"
            return True, "endpoint configured (reachability unverified)"
        if provider.kind == "native":
            package = provider.native_package
            if not package:
                return False, "native provider requires native_package"
            import importlib.util

            if importlib.util.find_spec(package) is None:
                return False, f"optional package {package!r} is not installed"
            return True, f"native adapter package {package!r} installed"
        # Unreachable for the declared Literal, kept defensively for forward
        # compatibility when a new provider kind is added to the schema.
        return False, f"unknown provider kind {provider.kind!r}"  # type: ignore[unreachable]

    def describe(self) -> dict[str, Any]:
        """Secret-free configuration summary (safe to persist or log)."""
        return {
            "enabled": self.enabled,
            "engine": self.engine,
            "checkpoint_backend": self.checkpoint_backend,
            "providers": [provider.describe() for provider in self.providers],
            "models": [
                {
                    "provider": model.provider,
                    "alias": model.alias,
                    "model_id": model.model_id,
                    "capabilities": model.capabilities.model_dump(mode="json"),
                }
                for model in self.models
            ],
            "roles": {
                role: {
                    "provider": config.provider,
                    "model": config.model,
                    "temperature": config.temperature,
                }
                for role, config in self.roles.items()
            },
            "limits": self.limits.model_dump(mode="json"),
            "routing": self.routing.model_dump(mode="json"),
            "telemetry": {
                "mode": self.telemetry.mode,
                "service_name": self.telemetry.service_name,
            },
        }

    # -- construction -------------------------------------------------------
    @classmethod
    def from_settings(cls, settings: Any = None) -> HarnessConfig:
        """Build from ``Settings`` (``ENZYME_X_AGENT_HARNESS_*``)."""
        if settings is None:
            from enzyme_x.config import get_settings

            settings = get_settings()
        providers = _parse_json_list(
            getattr(settings, "agent_harness_providers", None), "providers"
        )
        models = _parse_json_list(getattr(settings, "agent_harness_models", None), "models")
        roles = _parse_roles(getattr(settings, "agent_harness_roles", None))
        policy_overrides = _parse_json_object(
            getattr(settings, "agent_harness_routing", None), "routing"
        )
        limits = RuntimeLimits(
            max_workers=settings.agent_harness_max_workers,
            task_wall_clock_seconds=settings.agent_harness_task_timeout,
            session_wall_clock_seconds=settings.agent_harness_session_timeout,
            max_tool_calls=settings.agent_harness_max_tool_calls,
            max_delegation_depth=settings.agent_harness_max_delegation_depth,
            max_model_calls=settings.agent_harness_max_model_calls,
            max_tokens=settings.agent_harness_max_tokens,
            max_cost_usd=settings.agent_harness_max_cost_usd,
            max_retries=settings.agent_harness_max_retries,
            max_context_bytes=settings.agent_harness_max_context_bytes,
            max_artifact_bytes=settings.agent_harness_max_artifact_bytes,
            max_payload_bytes=settings.agent_harness_max_payload_bytes,
        )
        routing = RoutingPolicy(**policy_overrides)
        return cls(
            enabled=bool(settings.agent_harness_enabled),
            engine=settings.agent_harness_engine,
            providers=[ProviderSpec.model_validate(item) for item in providers],
            models=[ModelAliasSpec.model_validate(item) for item in models],
            roles=roles,
            limits=limits,
            routing=routing,
            telemetry=TelemetryConfig(mode=settings.agent_harness_telemetry),
            checkpoint_backend=settings.agent_harness_checkpoint_backend,
            checkpoint_dir=settings.agent_harness_checkpoint_dir,
            system_prompt_extra=getattr(settings, "agent_harness_system_prompt_extra", "") or "",
        )

    @classmethod
    def fake(cls, *, engine: EngineName = "fake", **limits: Any) -> HarnessConfig:
        """A fully offline config for tests: fake supervisor/worker/critic."""
        return cls(
            enabled=True,
            engine=engine,
            providers=[
                ProviderSpec(name="fake-main", kind="fake"),
                ProviderSpec(name="fake-independent", kind="fake"),
            ],
            models=[
                ModelAliasSpec(
                    provider="fake-main",
                    alias="reasoner",
                    capabilities=CapabilitySet(
                        supports_tools=True,
                        supports_structured_output=True,
                        supports_streaming=True,
                        context_window=128_000,
                        cost_per_1k_input_tokens=0.0005,
                        cost_per_1k_output_tokens=0.0015,
                    ),
                ),
                ModelAliasSpec(
                    provider="fake-main",
                    alias="cheap",
                    capabilities=CapabilitySet(
                        supports_tools=True,
                        supports_structured_output=True,
                        supports_streaming=False,
                        context_window=32_000,
                        cost_per_1k_input_tokens=0.0001,
                        cost_per_1k_output_tokens=0.0002,
                    ),
                ),
                ModelAliasSpec(
                    provider="fake-independent",
                    alias="critic",
                    capabilities=CapabilitySet(
                        supports_structured_output=True,
                        context_window=64_000,
                        cost_per_1k_input_tokens=0.0004,
                        cost_per_1k_output_tokens=0.0008,
                    ),
                ),
            ],
            roles={
                "supervisor": RoleConfig(provider="fake-main", model="reasoner"),
                "worker": RoleConfig(provider="fake-main", model="cheap"),
                "critic": RoleConfig(provider="fake-independent", model="critic"),
            },
            limits=RuntimeLimits(**limits),
            routing=RoutingPolicy(allow_fake_models=True),
        )


def _parse_json_list(raw: str | None, label: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HarnessConfigurationError(f"{label} must be valid JSON: {exc}") from exc
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise HarnessConfigurationError(f"{label} must be a JSON list of objects")
    return [dict(item) for item in value]


def _parse_json_object(raw: str | None, label: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HarnessConfigurationError(f"{label} must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise HarnessConfigurationError(f"{label} must be a JSON object")
    return dict(value)


def _parse_roles(raw: str | None) -> dict[str, RoleConfig]:
    parsed = _parse_json_object(raw, "roles")
    roles: dict[str, RoleConfig] = {}
    for role, spec in parsed.items():
        if isinstance(spec, str):
            # Accept the shorthand "provider:alias".
            provider, _, alias = spec.partition(":")
            if not provider or not alias:
                raise HarnessConfigurationError(f"role {role!r} shorthand must be 'provider:alias'")
            roles[role] = RoleConfig(provider=provider, model=alias)
        elif isinstance(spec, dict):
            roles[role] = RoleConfig.model_validate(spec)
        else:
            raise HarnessConfigurationError(f"role {role!r} must be a string or object")
    return roles


__all__ = [
    "CheckpointBackend",
    "EngineName",
    "HarnessConfig",
    "ModelAliasSpec",
    "ProviderKind",
    "ProviderSpec",
    "RoleConfig",
    "RoutingPolicy",
    "RuntimeLimits",
    "TelemetryConfig",
]
