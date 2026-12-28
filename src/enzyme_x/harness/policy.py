"""Policy gate and budget accounting for harness runs.

Policy is code, not prompt text: engines consult the gate before every tool
call, and a gate denial is final for that step. The defaults allow read-only
work and staged evidence writes, and require an EGIR-recorded decision before
evidence promotion, expensive computation, external submission or destructive
change.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from enzyme_x.core.exceptions import ConfigurationError
from enzyme_x.harness.contracts import (
    BudgetUsage,
    GateDecision,
    HarnessBudget,
    ToolRisk,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from enzyme_x.config import Settings
    from enzyme_x.harness.tools import ToolSpec

DEFAULT_ALLOWED_RISKS = frozenset({ToolRisk.READ_ONLY, ToolRisk.STAGED_WRITE})
DEFAULT_APPROVAL_RISKS = frozenset(
    {
        ToolRisk.GOVERNANCE_GATED,
        ToolRisk.EXPENSIVE_COMPUTE,
        ToolRisk.EXTERNAL_SUBMISSION,
        ToolRisk.DESTRUCTIVE,
    }
)


@dataclass(frozen=True)
class PolicyDecision:
    decision: GateDecision
    reason: str
    requirements: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return self.decision is GateDecision.ALLOW

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reason": self.reason,
            "requirements": list(self.requirements),
        }


@dataclass(frozen=True)
class HarnessPolicy:
    """Immutable run policy shared by every harness engine."""

    allowed_risks: frozenset[ToolRisk] = DEFAULT_ALLOWED_RISKS
    approval_risks: frozenset[ToolRisk] = DEFAULT_APPROVAL_RISKS
    denied_tools: frozenset[str] = frozenset()
    allowed_tools: frozenset[str] | None = None
    allow_network: bool = True
    budget: HarnessBudget = field(default_factory=HarnessBudget)
    max_approvals_per_run: int = 25
    central_enforced: bool = True
    """Whether the central policy layer may deny a step. Set false only by a dry-run
    operator configuration; it never widens the harness's own risk rules."""

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> HarnessPolicy:
        """Build a policy from settings, then apply explicit overrides."""
        overrides = dict(overrides or {})
        allowed = set(DEFAULT_ALLOWED_RISKS)
        for raw in overrides.get("allowed_risks") or ():
            allowed.add(_risk(raw))
        denied_risks = {_risk(raw) for raw in overrides.get("denied_risks") or ()}
        allowed -= denied_risks
        approval = set(DEFAULT_APPROVAL_RISKS) | {
            _risk(raw) for raw in overrides.get("approval_risks") or ()
        }
        approval -= allowed
        defaults = HarnessBudget()
        budget = HarnessBudget(
            max_steps=_as_int(
                overrides.get("max_steps")
                or getattr(settings, "harness_max_steps", defaults.max_steps)
            ),
            max_tool_calls=_as_int(
                overrides.get("max_tool_calls")
                or getattr(settings, "harness_max_tool_calls", defaults.max_tool_calls)
            ),
            max_seconds=_as_float(
                overrides.get("max_seconds")
                or getattr(settings, "harness_max_seconds", defaults.max_seconds)
            ),
            max_retries_per_step=_as_int(
                overrides.get("max_retries_per_step")
                if overrides.get("max_retries_per_step") is not None
                else getattr(settings, "harness_max_retries_per_step", 1)
            ),
        )
        allowed_tools = overrides.get("allowed_tools")
        denied_tools = overrides.get("denied_tools")
        return cls(
            allowed_risks=frozenset(allowed),
            approval_risks=frozenset(approval),
            denied_tools=frozenset(denied_tools or ()),
            allowed_tools=(frozenset(allowed_tools) if allowed_tools is not None else None),
            allow_network=bool(
                overrides.get("allow_network")
                if overrides.get("allow_network") is not None
                else getattr(settings, "harness_allow_network_tools", True)
            ),
            budget=budget,
            max_approvals_per_run=_as_int(
                overrides.get("max_approvals_per_run")
                or getattr(settings, "harness_max_approvals_per_run", 25)
            ),
            central_enforced=bool(getattr(settings, "policy_enforce", True)),
        )

    def decide(
        self,
        spec: ToolSpec,
        *,
        step_key: str,
        approved_steps: frozenset[str] = frozenset(),
    ) -> PolicyDecision:
        """Return the gate decision for one prospective tool call."""
        if spec.name in self.denied_tools:
            return PolicyDecision(GateDecision.DENY, "tool_denied_by_policy")
        if self.allowed_tools is not None and spec.name not in self.allowed_tools:
            return PolicyDecision(GateDecision.DENY, "tool_not_in_allowlist")
        if spec.network and not self.allow_network:
            return PolicyDecision(GateDecision.DENY, "network_tools_disabled")
        # An MCP caller has already asked the engine with the real principal; asking again
        # here would re-ask as an anonymous harness run and deny a human's own action.
        if not getattr(spec, "central_checked", False):
            central = self._central_denial(spec, step_key=step_key)
            if central is not None:
                return central
        if spec.risk in self.approval_risks:
            requirement = f"egir_decision:{step_key}"
            if step_key in approved_steps:
                return PolicyDecision(GateDecision.ALLOW, "approved_by_egir_decision")
            return PolicyDecision(
                GateDecision.REQUIRE_APPROVAL,
                f"risk_requires_approval:{spec.risk.value}",
                (requirement,),
            )
        if spec.risk in self.allowed_risks:
            return PolicyDecision(GateDecision.ALLOW, "risk_allowed")
        return PolicyDecision(GateDecision.DENY, f"risk_not_allowed:{spec.risk.value}")

    def _central_denial(
        self, spec: ToolSpec, *, step_key: str, session_id: str | None = None
    ) -> PolicyDecision | None:
        """Ask the central policy layer; it may deny, it may never widen this policy.

        A run's step-keyed approval is an approval to *do this step*, not permission to use a
        tool an agent is not allowed to use at all (evidence review, locked-test changes,
        destructive database work, package installation).
        """

        from enzyme_x.policy.bridge import engine_denial_for_tool
        from enzyme_x.policy.semantics import as_gate

        try:
            verdict = engine_denial_for_tool(
                spec.name,
                risk=spec.risk,
                network=bool(getattr(spec, "network", False)),
                session_id=session_id,
                service=str(getattr(spec, "service", "") or ""),
            )
        except Exception as exc:  # noqa: BLE001 - a guard that breaks must not allow
            return PolicyDecision(
                GateDecision.DENY,
                f"policy_engine_unavailable:{exc}",
                ("policy_engine_unavailable",),
            )
        if verdict is None or not self.central_enforced:
            return None
        return PolicyDecision(
            as_gate(verdict),
            f"central_policy:{verdict.reason.value}",
            tuple(verdict.requirements),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "allowed_risks": sorted(r.value for r in self.allowed_risks),
            "approval_risks": sorted(r.value for r in self.approval_risks),
            "denied_tools": sorted(self.denied_tools),
            "allowed_tools": (
                sorted(self.allowed_tools) if self.allowed_tools is not None else None
            ),
            "allow_network": self.allow_network,
            "budget": self.budget.model_dump(mode="json"),
            "max_approvals_per_run": self.max_approvals_per_run,
            "central_enforced": self.central_enforced,
        }


def _as_int(value: Any) -> int:
    return int(str(value))


def _as_float(value: Any) -> float:
    return float(str(value))


def _risk(value: Any) -> ToolRisk:
    try:
        return ToolRisk(str(value))
    except ValueError as exc:  # pragma: no cover - defensive, config validation
        raise ConfigurationError(f"unknown tool risk class: {value!r}") from exc


class BudgetTracker:
    """Tracks step/tool-call/wall-clock usage for one run."""

    def __init__(self, budget: HarnessBudget, usage: BudgetUsage | None = None) -> None:
        self.budget = budget
        self.usage = usage.model_copy(deep=True) if usage else BudgetUsage()
        self._started = time.monotonic()

    def elapsed_seconds(self) -> float:
        return self.usage.seconds + max(0.0, time.monotonic() - self._started)

    def remaining(self) -> dict[str, float]:
        return {
            "steps": self.budget.max_steps - self.usage.steps,
            "tool_calls": self.budget.max_tool_calls - self.usage.tool_calls,
            "seconds": self.budget.max_seconds - self.elapsed_seconds(),
        }

    def check(self) -> tuple[bool, str | None]:
        if self.usage.steps >= self.budget.max_steps:
            return False, "max_steps"
        if self.usage.tool_calls >= self.budget.max_tool_calls:
            return False, "max_tool_calls"
        if self.elapsed_seconds() >= self.budget.max_seconds:
            return False, "max_seconds"
        return True, None

    def note_step(self) -> None:
        self.usage.steps += 1

    def note_tool_call(self, count: int = 1) -> None:
        self.usage.tool_calls += count

    def note_retry(self) -> None:
        self.usage.retries += 1

    def snapshot(self) -> BudgetUsage:
        usage = self.usage.model_copy(deep=True)
        usage.seconds = round(self.elapsed_seconds(), 3)
        return usage

    def settle(self) -> BudgetUsage:
        self.usage.seconds = round(self.elapsed_seconds(), 3)
        self._started = time.monotonic()
        return self.snapshot()
