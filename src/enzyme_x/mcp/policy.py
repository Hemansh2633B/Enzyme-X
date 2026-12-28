"""Central authorisation for MCP calls.

Three things decide whether a call may run, and all three are enforced here so a
server module cannot opt out:

1. **Role** — the caller's agent role must be listed on the exposure. Workers
   and critics are read-only; only the supervisor may request writes.
2. **Grants** — writes, compute and network calls additionally need an explicit
   ``tool:<name>`` grant (or the ``mcp:write`` scope) and an authenticated actor.
3. **Central policy engine** — :mod:`enzyme_x.policy` decides first, from the
   principal, the exposure's declared capability and its data classification. A denial
   there is final: no grant, scope or approval in this module can outvote it.
4. **Harness policy** — the same :class:`enzyme_x.harness.policy.HarnessPolicy` that
   gates harness tool calls, using the exposure's declared ``harness_risk``. Approval
   requirements come from there, not from prose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from enzyme_x.harness.contracts import GateDecision
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.mcp.schemas import EgressProfile, McpToolSpec, PermissionClass
from enzyme_x.policy.bridge import enforce_tool_call
from enzyme_x.policy.semantics import as_gate

WRITE_SCOPE = "mcp:write"
NETWORK_SCOPE = "mcp:network"


@dataclass(frozen=True)
class AccessContext:
    """Who is calling, through which surface, with which grants."""

    actor: str = "anonymous"
    role: str = "worker"
    authenticated: bool = False
    scopes: frozenset[str] = frozenset()
    grants: frozenset[str] = frozenset()
    transport: str = "stdio"
    session_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def has_grant(self, tool_name: str) -> bool:
        return tool_name in self.grants or f"tool:{tool_name}" in self.grants

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes

    def describe(self) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "role": self.role,
            "authenticated": self.authenticated,
            "transport": self.transport,
            "scopes": sorted(self.scopes),
            "grants": sorted(self.grants),
        }


@dataclass(frozen=True)
class PermissionDecision:
    """Allow / deny / require-approval, with a reason a log can keep."""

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


def _deny(reason: str, *requirements: str) -> PermissionDecision:
    return PermissionDecision(GateDecision.DENY, reason, tuple(requirements))


def _approval(reason: str, *requirements: str) -> PermissionDecision:
    return PermissionDecision(GateDecision.REQUIRE_APPROVAL, reason, tuple(requirements))


def _allow(reason: str) -> PermissionDecision:
    return PermissionDecision(GateDecision.ALLOW, reason)


def authorize(
    spec: McpToolSpec,
    access: AccessContext,
    *,
    policy: HarnessPolicy | None = None,
    extra_grant: bool = False,
) -> PermissionDecision:
    """Decide whether ``access`` may call ``spec`` right now."""
    if access.role not in spec.allowed_roles:
        return _deny(
            f"role {access.role!r} is not allowed to call {spec.name!r}",
            f"allowed_roles={sorted(spec.allowed_roles)}",
        )

    central = _central_verdict(spec, access)
    if central is not None and not central.allowed:
        return PermissionDecision(
            as_gate(central),
            f"policy {central.reason.value}: {central.explanation}",
            tuple(central.requirements),
        )

    if spec.permission is PermissionClass.READ:
        return _allow("read-only exposure")

    tools_policy = policy or HarnessPolicy()
    granted = extra_grant or access.has_grant(spec.name) or access.has_scope(WRITE_SCOPE)
    if spec.permission is PermissionClass.NETWORK:
        # A pinned-upstream call goes to fixed official hosts chosen by
        # Enzyme-X, so it does not need the arbitrary-URL network policy. It
        # still needs the network scope (or a per-tool grant) and an
        # authenticated caller.
        if spec.egress is not EgressProfile.PINNED_UPSTREAM and not tools_policy.allow_network:
            return _deny("network tools are disabled by policy", "allow_network=true")
        granted = granted and (access.has_scope(NETWORK_SCOPE) or access.has_grant(spec.name))
    if not granted:
        return _deny(
            f"{spec.permission.value} call to {spec.name!r} needs an explicit tool grant",
            f"grant=tool:{spec.name}",
        )
    if not access.authenticated:
        return _deny(
            "writes, compute and network calls require an authenticated caller",
            "authentication",
        )

    target = _policy_target(spec)
    decision = tools_policy.decide(target, step_key=f"mcp.{spec.name}")
    if decision.decision is GateDecision.DENY:
        return _deny(
            f"policy engine denied {spec.name!r}: {decision.reason}", *decision.requirements
        )
    if decision.decision is GateDecision.REQUIRE_APPROVAL:
        return _approval(
            f"policy engine requires approval for {spec.name!r}: {decision.reason}",
            *decision.requirements,
        )
    return _allow(f"{spec.permission.value} granted by policy")


def _central_verdict(spec: McpToolSpec, access: AccessContext) -> Any:
    """Ask the central engine; an engine problem must not become an allow."""

    try:
        return enforce_tool_call(spec, access, enforce=False)
    except Exception as exc:  # noqa: BLE001 - fail closed, never open
        return _fail_closed(spec, exc)


def _fail_closed(spec: McpToolSpec, exc: Exception) -> Any:
    from enzyme_x.policy.contracts import PolicyVerdict
    from enzyme_x.policy.semantics import PolicyDecision, ReasonCode

    return PolicyVerdict(
        decision=PolicyDecision.DENY,
        reason=ReasonCode.PRINCIPAL_NOT_PERMITTED,
        explanation=f"the central policy engine could not decide for {spec.name!r}: {exc}",
        rule="policy.engine",
        requirements=("policy_engine_unavailable",),
    )


def _policy_target(spec: McpToolSpec) -> Any:
    """Adapt an MCP exposure to the harness policy's tool interface."""

    @dataclass(frozen=True)
    class _Target:
        name: str
        risk: Any
        network: bool = False
        scopes: tuple[str, ...] = ()
        central_checked: bool = True
        """The central engine was asked with the caller's real principal, above."""

    return _Target(name=spec.name, risk=spec.harness_risk, network=spec.network)


def default_access_for_transport(transport: str) -> AccessContext:
    """Local stdio has no HTTP identity: read-only, no writes, no network."""
    return AccessContext(
        actor=f"{transport}-local",
        role="worker",
        authenticated=False,
        transport=transport,
        grants=frozenset(),
        scopes=frozenset(),
    )


__all__ = [
    "NETWORK_SCOPE",
    "WRITE_SCOPE",
    "AccessContext",
    "PermissionDecision",
    "authorize",
    "default_access_for_transport",
]
