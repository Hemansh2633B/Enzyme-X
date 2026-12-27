"""Configuration validation and capability-aware routing (offline)."""

from __future__ import annotations

import json

import pytest

from enzyme_x.agent_harness.config import (
    HarnessConfig,
    ModelAliasSpec,
    ProviderSpec,
    RoleConfig,
    RoutingPolicy,
    RuntimeLimits,
)
from enzyme_x.agent_harness.exceptions import (
    HarnessConfigurationError,
    RoutingError,
)
from enzyme_x.agent_harness.routing import ModelRouter, RoutingContext
from enzyme_x.agent_harness.schemas import (
    AgentRole,
    BudgetSnapshot,
    CapabilityRequirement,
    CapabilitySet,
)


def _config(**overrides) -> HarnessConfig:
    base = HarnessConfig.fake()
    return base.model_copy(update=overrides) if overrides else base


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def test_fake_config_is_complete_and_valid() -> None:
    config = HarnessConfig.fake()
    assert config.enabled is True
    assert set(config.roles) == {"supervisor", "worker", "critic"}
    assert config.selection_for(AgentRole.SUPERVISOR).available is True
    assert config.selection_for(AgentRole.SUPERVISOR).is_fake is True


def test_unknown_role_is_rejected() -> None:
    with pytest.raises(ValueError):
        HarnessConfig.fake().model_copy(
            update={"roles": {"planner": RoleConfig(provider="fake-main", model="reasoner")}}
        ).model_validate(
            {
                **HarnessConfig.fake().model_dump(),
                "roles": {"planner": {"provider": "fake-main", "model": "reasoner"}},
            }
        )


def test_role_referencing_undeclared_alias_is_rejected() -> None:
    payload = HarnessConfig.fake().model_dump()
    payload["roles"]["supervisor"] = {"provider": "fake-main", "model": "does-not-exist"}
    with pytest.raises(ValueError, match="undeclared alias"):
        HarnessConfig.model_validate(payload)


def test_enabled_config_requires_supervisor() -> None:
    payload = HarnessConfig.fake().model_dump()
    payload["roles"].pop("supervisor")
    payload["roles"].pop("worker")
    payload["roles"].pop("critic")
    with pytest.raises(ValueError, match="supervisor"):
        HarnessConfig.model_validate(payload)


def test_inline_secrets_are_rejected() -> None:
    # Provider specs have no secret-valued field at all: passing one is an
    # (extra="forbid") validation error rather than a silently stored key.
    with pytest.raises(ValueError, match="api_key"):
        ProviderSpec(name="main", kind="openai_compatible", api_key="sk-real-key")  # type: ignore[call-arg]


def test_provider_availability_never_reads_network(monkeypatch) -> None:
    monkeypatch.delenv("ENZYME_X_TEST_BASE_URL", raising=False)
    monkeypatch.delenv("ENZYME_X_TEST_KEY", raising=False)
    config = HarnessConfig(
        enabled=True,
        providers=[
            ProviderSpec(
                name="main",
                kind="openai_compatible",
                base_url_env="ENZYME_X_TEST_BASE_URL",
                api_key_env="ENZYME_X_TEST_KEY",
            )
        ],
        models=[ModelAliasSpec(provider="main", alias="m1")],
        roles={"supervisor": RoleConfig(provider="main", model="m1")},
    )
    selection = config.selection_for(AgentRole.SUPERVISOR)
    assert selection.available is False
    assert "ENZYME_X_TEST_BASE_URL" in selection.availability_reason
    monkeypatch.setenv("ENZYME_X_TEST_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("ENZYME_X_TEST_KEY", "not-a-real-key")
    selection = config.selection_for(AgentRole.SUPERVISOR)
    assert selection.available is True
    assert "reachability unverified" in selection.availability_reason
    described = json.dumps(config.describe())
    assert "not-a-real-key" not in described
    assert "ENZYME_X_TEST_KEY" in described  # the *name* is fine


def test_native_provider_availability_checks_imports(monkeypatch) -> None:
    config = HarnessConfig(
        enabled=True,
        providers=[
            ProviderSpec(name="native", kind="native", native_package="definitely_absent_pkg")
        ],
        models=[ModelAliasSpec(provider="native", alias="m1")],
        roles={"supervisor": RoleConfig(provider="native", model="m1")},
    )
    selection = config.selection_for(AgentRole.SUPERVISOR)
    assert selection.available is False
    assert "not installed" in selection.availability_reason


def test_limits_are_sane() -> None:
    with pytest.raises(ValueError):
        RuntimeLimits(task_wall_clock_seconds=100, session_wall_clock_seconds=10)
    with pytest.raises(ValueError):
        RuntimeLimits(retry_base_delay_seconds=5, max_retry_delay_seconds=1)
    with pytest.raises(ValueError):
        RuntimeLimits(max_workers=0)


def test_from_settings_parses_json_configuration(monkeypatch, settings) -> None:
    monkeypatch.setenv("ENZYME_X_AGENT_HARNESS_ENABLED", "true")
    monkeypatch.setenv(
        "ENZYME_X_AGENT_HARNESS_PROVIDERS",
        json.dumps([{"name": "main", "kind": "fake"}]),
    )
    monkeypatch.setenv(
        "ENZYME_X_AGENT_HARNESS_MODELS",
        json.dumps(
            [
                {
                    "provider": "main",
                    "alias": "reasoner",
                    "capabilities": {"supports_tools": True, "context_window": 100000},
                }
            ]
        ),
    )
    monkeypatch.setenv("ENZYME_X_AGENT_HARNESS_ROLES", json.dumps({"supervisor": "main:reasoner"}))
    monkeypatch.setenv("ENZYME_X_AGENT_HARNESS_MAX_WORKERS", "3")
    from enzyme_x.config import Settings

    effective = Settings(
        environment="test",
        data_dir=settings.data_dir,
        database_url=settings.database_url,
    )
    config = HarnessConfig.from_settings(effective)
    assert config.enabled is True
    assert config.roles["supervisor"].label == "main:reasoner"
    assert config.limits.max_workers == 3
    assert config.routing.allow_fake_models is False


def test_from_settings_rejects_bad_json(monkeypatch, settings) -> None:
    monkeypatch.setenv("ENZYME_X_AGENT_HARNESS_PROVIDERS", "{not json")
    from enzyme_x.config import Settings

    effective = Settings(
        environment="test", data_dir=settings.data_dir, database_url=settings.database_url
    )
    with pytest.raises(HarnessConfigurationError):
        HarnessConfig.from_settings(effective)


def test_disabled_harness_marks_models_unavailable() -> None:
    config = HarnessConfig.fake().model_copy(update={"enabled": False})
    selection = config.selection_for(AgentRole.SUPERVISOR)
    assert selection.available is False
    assert "disabled" in selection.availability_reason


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------
def test_routing_selects_the_configured_alias() -> None:
    config = HarnessConfig.fake()
    decision = ModelRouter(config).route(
        AgentRole.SUPERVISOR,
        context=RoutingContext(preferred_label="fake-main:reasoner"),
    )
    assert decision.routed is True
    assert decision.selected is not None
    assert decision.selected.label == "fake-main:reasoner"
    assert any("role=supervisor" in line for line in decision.rationale)


def test_unknown_capability_never_satisfies_a_requirement() -> None:
    config = HarnessConfig.fake()
    router = ModelRouter(config)
    requirement = CapabilityRequirement(supports_tools=True)
    # The critic alias declares no tool support either way → unknown → rejected.
    critic_only = [
        candidate
        for candidate in router.candidates(AgentRole.CRITIC)
        if candidate.label == "fake-independent:critic"
    ]
    decision = router.route(AgentRole.CRITIC, requirement, candidates=critic_only)
    assert decision.routed is False
    reasons = {item["model"]: item["reasons"] for item in decision.rejected}
    assert "tools_unknown" in reasons["fake-independent:critic"]
    # A model that declares tool support does satisfy the same requirement.
    declared = router.route(AgentRole.SUPERVISOR, requirement)
    assert declared.routed is True
    assert declared.selected is not None
    assert declared.selected.capabilities.supports_tools is True


def test_declared_structured_output_requirement_is_enforced() -> None:
    config = HarnessConfig.fake()
    requirement = CapabilityRequirement(supports_structured_output=True)
    decision = ModelRouter(config).route(AgentRole.SUPERVISOR, requirement)
    assert decision.routed is True
    assert decision.selected is not None
    assert decision.selected.capabilities.supports_structured_output is True


def test_context_requirement_rejects_small_windows() -> None:
    config = HarnessConfig.fake()
    requirement = CapabilityRequirement(min_context_tokens=200_000)
    decision = ModelRouter(config).route(AgentRole.WORKER, requirement)
    assert decision.routed is False
    flat = " ".join(decision.rationale)
    assert "context_window_too_small" in flat


def test_fake_models_are_rejected_unless_policy_allows_them() -> None:
    config = HarnessConfig.fake().model_copy(
        update={"routing": RoutingPolicy(allow_fake_models=False)}
    )
    decision = ModelRouter(config).route(AgentRole.SUPERVISOR)
    assert decision.routed is False
    assert any("fake_models_disallowed" in json.dumps(item) for item in decision.rejected)


def test_provider_allowlist_is_respected() -> None:
    config = HarnessConfig.fake().model_copy(
        update={
            "routing": RoutingPolicy(allow_fake_models=True, allowed_providers=["fake-independent"])
        }
    )
    decision = ModelRouter(config).route(AgentRole.SUPERVISOR)
    assert decision.routed is True
    assert decision.selected is not None
    assert decision.selected.provider == "fake-independent"


def test_critic_independence_is_enforced_by_default() -> None:
    config = HarnessConfig.fake()
    decision = ModelRouter(config).route(
        AgentRole.CRITIC, context=RoutingContext(supervisor_provider="fake-main")
    )
    assert decision.routed is True
    assert decision.selected is not None
    assert decision.selected.provider != "fake-main"
    # Same provider would be rejected if it were the only candidate.
    same_provider = [
        candidate
        for candidate in ModelRouter(config).candidates(AgentRole.CRITIC)
        if candidate.provider == "fake-main"
    ]
    decision = ModelRouter(config).route(
        AgentRole.CRITIC,
        context=RoutingContext(supervisor_provider="fake-main"),
        candidates=same_provider,
    )
    assert decision.routed is False
    assert any("critic_not_independent" in json.dumps(item) for item in decision.rejected)


def test_route_or_raise_reports_routing_failure() -> None:
    config = HarnessConfig.fake()
    exhausted = BudgetSnapshot(max_model_calls=0, max_tool_calls=0, max_tokens=0)
    with pytest.raises(RoutingError):
        ModelRouter(config).route_or_raise(
            AgentRole.SUPERVISOR, context=RoutingContext(budget=exhausted)
        )


def test_budget_is_considered_before_routing() -> None:
    config = HarnessConfig.fake()
    exhausted = BudgetSnapshot(max_model_calls=0, max_tool_calls=5, max_tokens=1000)
    decision = ModelRouter(config).route(
        AgentRole.SUPERVISOR, context=RoutingContext(budget=exhausted)
    )
    assert decision.routed is False
    assert any("no_model_calls_remaining" in json.dumps(item) for item in decision.rejected)


def test_cost_ceiling_rejects_unknown_cost_models() -> None:
    # A model with no declared cost cannot be checked against a cost ceiling.
    config = HarnessConfig(
        enabled=True,
        providers=[ProviderSpec(name="p", kind="fake")],
        models=[ModelAliasSpec(provider="p", alias="unpriced")],
        roles={"supervisor": RoleConfig(provider="p", model="unpriced")},
        routing=RoutingPolicy(allow_fake_models=True, max_cost_per_call_usd=0.01),
    )
    decision = ModelRouter(config).route(AgentRole.SUPERVISOR)
    assert decision.routed is False
    assert any("cost_unknown_for_ceiling" in json.dumps(item) for item in decision.rejected)

    # A declared cost within the ceiling is accepted.
    priced = config.model_copy(
        update={
            "models": [
                ModelAliasSpec(
                    provider="p",
                    alias="unpriced",
                    capabilities=CapabilitySet(
                        cost_per_1k_input_tokens=0.0001, cost_per_1k_output_tokens=0.0001
                    ),
                )
            ]
        }
    )
    assert ModelRouter(priced).route(AgentRole.SUPERVISOR).routed is True


def test_lowest_cost_preference_is_deterministic() -> None:
    config = HarnessConfig(
        enabled=True,
        providers=[ProviderSpec(name="p", kind="fake")],
        models=[
            ModelAliasSpec(
                provider="p",
                alias="expensive",
                capabilities=CapabilitySet(
                    cost_per_1k_input_tokens=5.0, cost_per_1k_output_tokens=5.0
                ),
            ),
            ModelAliasSpec(
                provider="p",
                alias="cheap",
                capabilities=CapabilitySet(
                    cost_per_1k_input_tokens=0.1, cost_per_1k_output_tokens=0.1
                ),
            ),
        ],
        roles={"supervisor": RoleConfig(provider="p", model="expensive")},
        routing=RoutingPolicy(allow_fake_models=True, prefer_lowest_cost=True),
    )
    decision = ModelRouter(config).route(AgentRole.SUPERVISOR)
    assert decision.selected is not None and decision.selected.label == "p:cheap"
    preferred = ModelRouter(config).route(
        AgentRole.SUPERVISOR, context=RoutingContext(preferred_label="p:expensive")
    )
    assert preferred.selected is not None and preferred.selected.label == "p:expensive"


def test_route_decision_serializes_without_secrets(settings, monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_AGENT_HARNESS_TEST_KEY", "sk-should-never-appear")
    config = HarnessConfig(
        enabled=True,
        providers=[
            ProviderSpec(
                name="main",
                kind="openai_compatible",
                base_url_env="ENZYME_X_AGENT_HARNESS_TEST_URL",
                api_key_env="ENZYME_X_AGENT_HARNESS_TEST_KEY",
            )
        ],
        models=[ModelAliasSpec(provider="main", alias="m1")],
        roles={"supervisor": RoleConfig(provider="main", model="m1")},
    )
    decision = ModelRouter(config).route(AgentRole.SUPERVISOR)
    blob = json.dumps(decision.model_dump(mode="json"))
    assert "sk-should-never-appear" not in blob
    assert decision.routed is False  # base URL is unset
