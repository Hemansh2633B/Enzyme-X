"""Capability-aware model routing with a recorded rationale.

Routing never invents knowledge: a capability declared as unknown cannot satisfy
a requirement, and an unavailable model is never selected. The decision (and why
every rejected candidate was rejected) is persisted with the task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from enzyme_x.agent_harness.config import HarnessConfig, RoutingPolicy
from enzyme_x.agent_harness.exceptions import RoutingError
from enzyme_x.agent_harness.schemas import (
    AgentRole,
    BudgetSnapshot,
    CapabilityRequirement,
    ModelSelection,
    RouteDecision,
)

_ASSUMED_OUTPUT_TOKENS = 512


@dataclass(frozen=True)
class RoutingContext:
    """Extra inputs that are not part of the requirement itself."""

    budget: BudgetSnapshot | None = None
    supervisor_provider: str | None = None
    preferred_label: str | None = None


class ModelRouter:
    """Deterministic, capability-first router over declared model aliases."""

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config
        self.policy: RoutingPolicy = config.routing

    # -- candidates ---------------------------------------------------------
    def candidates(self, role: AgentRole) -> list[ModelSelection]:
        """All declared aliases, with the role's configured alias first."""
        selections: list[ModelSelection] = []
        seen: set[str] = set()
        try:
            preferred = self.config.selection_for(role)
        except Exception:  # pragma: no cover - missing role config
            preferred = None
        if preferred is not None:
            selections.append(preferred)
            seen.add(preferred.label)
        for model in self.config.models:
            label = f"{model.provider}:{model.alias}"
            if label in seen:
                continue
            try:
                provider = self.config.provider(model.provider)
            except Exception:  # pragma: no cover - guarded by validation
                continue
            available, reason = self.config._availability(provider, model)
            selections.append(
                ModelSelection(
                    role=role,
                    provider=model.provider,
                    model_alias=model.alias,
                    model_id=model.model_id,
                    capabilities=model.capabilities,
                    available=available,
                    availability_reason=reason,
                    is_fake=provider.kind in {"fake", "deterministic"},
                )
            )
            seen.add(label)
        return selections

    # -- routing ------------------------------------------------------------
    def requirement_for(
        self,
        role: AgentRole,
        *,
        needs_tools: bool | None = None,
        needs_structured_output: bool | None = None,
        min_context_tokens: int | None = None,
    ) -> CapabilityRequirement:
        return CapabilityRequirement(
            supports_tools=(self.policy.supports_tools if needs_tools is None else needs_tools),
            supports_structured_output=(
                self.policy.supports_structured_output
                if needs_structured_output is None
                else needs_structured_output
            ),
            min_context_tokens=(
                self.policy.min_context_tokens if min_context_tokens is None else min_context_tokens
            ),
        )

    def route(
        self,
        role: AgentRole,
        requirement: CapabilityRequirement | None = None,
        *,
        context: RoutingContext | None = None,
        candidates: list[ModelSelection] | None = None,
    ) -> RouteDecision:
        requirement = requirement or self.requirement_for(role)
        context = context or RoutingContext()
        pool = candidates if candidates is not None else self.candidates(role)

        rationale: list[str] = [
            f"role={role.value}",
            (
                "requirements="
                f"tools:{_tri(requirement.supports_tools)},"
                f"structured:{_tri(requirement.supports_structured_output)},"
                f"min_context:{requirement.min_context_tokens or 'any'}"
            ),
        ]
        if context.budget is not None:
            cost_budget = (
                "unbounded" if context.budget.max_cost_usd is None else context.budget.max_cost_usd
            )
            rationale.append(
                "budget="
                f"calls:{context.budget.max_model_calls},"
                f"tokens:{context.budget.max_tokens},"
                f"cost:{cost_budget}"
            )

        rejected: list[dict[str, Any]] = []
        eligible: list[ModelSelection] = []
        for candidate in pool:
            reasons: list[str] = []
            if not candidate.available:
                reasons.append(f"unavailable:{candidate.availability_reason or 'unknown'}")
            if candidate.is_fake and not self.policy.allow_fake_models:
                reasons.append("policy:fake_models_disallowed")
            if self.policy.allowed_providers and (
                candidate.provider not in self.policy.allowed_providers
            ):
                reasons.append(f"policy:provider_not_allowed({candidate.provider})")
            if (
                role is AgentRole.CRITIC
                and self.policy.require_critic_independence
                and context.supervisor_provider
                and candidate.provider == context.supervisor_provider
            ):
                reasons.append(f"policy:critic_not_independent({candidate.provider})")
            ok, capability_reasons = candidate.capabilities.satisfies(requirement)
            if not ok:
                reasons.extend(capability_reasons)
            budget_reason = self._budget_rejection(candidate, requirement, context)
            if budget_reason:
                reasons.append(budget_reason)
            if reasons:
                rejected.append({"model": candidate.label, "reasons": reasons})
                rationale.append(f"reject {candidate.label}: {', '.join(reasons)}")
            else:
                eligible.append(candidate)

        if not eligible:
            rationale.append("no eligible candidate; nothing was executed")
            return RouteDecision(
                role=role,
                selected=None,
                rationale=rationale,
                rejected=rejected,
                policy=self.policy.model_dump(mode="json"),
            )

        selected = self._select(eligible, context)
        rationale.append(f"select {selected.label}")
        if context.preferred_label and selected.label == context.preferred_label:
            rationale.append("selection matches the configured role alias")
        if len(eligible) > 1:
            rationale.append(
                "eligible alternates: " + ", ".join(c.label for c in eligible if c is not selected)
            )
        return RouteDecision(
            role=role,
            selected=selected,
            rationale=rationale,
            rejected=rejected,
            policy=self.policy.model_dump(mode="json"),
        )

    def route_or_raise(
        self,
        role: AgentRole,
        requirement: CapabilityRequirement | None = None,
        *,
        context: RoutingContext | None = None,
    ) -> RouteDecision:
        decision = self.route(role, requirement, context=context)
        if decision.selected is None:
            raise RoutingError(
                f"no eligible model for role {role.value}: " + "; ".join(decision.rationale[-3:])
            )
        return decision

    # -- helpers ------------------------------------------------------------
    def _select(self, eligible: list[ModelSelection], context: RoutingContext) -> ModelSelection:
        if context.preferred_label:
            for candidate in eligible:
                if candidate.label == context.preferred_label:
                    return candidate
        if self.policy.prefer_lowest_cost:

            def sort_key(candidate: ModelSelection) -> tuple[float, str]:
                cost = candidate.capabilities.estimate_cost_usd(
                    input_tokens=_ASSUMED_OUTPUT_TOKENS, output_tokens=_ASSUMED_OUTPUT_TOKENS
                )
                # Unknown cost sorts last but stays eligible (declared, not assumed).
                return (cost if cost is not None else float("inf"), candidate.label)

            return sorted(eligible, key=sort_key)[0]
        return eligible[0]

    def _budget_rejection(
        self,
        candidate: ModelSelection,
        requirement: CapabilityRequirement,
        context: RoutingContext,
    ) -> str | None:
        budget = context.budget
        if budget is not None:
            if budget.max_model_calls <= 0:
                return "budget:no_model_calls_remaining"
            if budget.max_tokens <= 0:
                return "budget:no_tokens_remaining"
        estimated = candidate.capabilities.estimate_cost_usd(
            input_tokens=requirement.min_context_tokens or _ASSUMED_OUTPUT_TOKENS,
            output_tokens=_ASSUMED_OUTPUT_TOKENS,
        )
        if self.policy.max_cost_per_call_usd is not None:
            if estimated is None:
                return "budget:cost_unknown_for_ceiling"
            if estimated > self.policy.max_cost_per_call_usd:
                return f"budget:estimated_cost_exceeds_ceiling({estimated:.6f})"
        if budget is not None and budget.max_cost_usd is not None:
            if estimated is None:
                return "budget:cost_unknown_but_cost_budget_set"
            if estimated > budget.max_cost_usd:
                return f"budget:insufficient_remaining_cost({estimated:.6f})"
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "policy": self.policy.model_dump(mode="json"),
            "candidates": [
                {
                    "role": role.value,
                    "models": [candidate.label for candidate in self.candidates(role)],
                }
                for role in AgentRole
            ],
        }


def _tri(value: bool) -> str:
    return "required" if value else "not_required"


__all__ = ["ModelRouter", "RoutingContext"]
