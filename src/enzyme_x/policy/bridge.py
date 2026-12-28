"""Adapters from the rest of the system onto the policy engine.

Three boundaries call this module and nothing else decides permissions:

* **tool invocation** — :func:`enforce_tool_call`, used by the MCP executor, so every agent
  tool call (workforce, workflow, harness, remote MCP) meets the same gate;
* **service boundaries** — :func:`enforce_service_action`, used by promotion, submission and
  trusted-write paths;
* **network/filesystem** — :func:`enforce_fetch` and :func:`enforce_path`, used by fetch tools
  and artifact writers.

Each helper builds a :class:`PolicyRequest` from typed values, asks the engine, records the
decision and either returns the verdict or raises the typed refusal.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from enzyme_x.policy.contracts import PolicyRequest, PolicyVerdict, Principal, Resource
from enzyme_x.policy.engine import PolicyEngine, default_engine
from enzyme_x.policy.semantics import (
    ApprovalRequired,
    Capability,
    PolicyDenied,
    PolicyError,
    PrincipalKind,
    ReasonCode,
    Sensitivity,
    TrustTier,
    WorkspaceViolation,
)
from enzyme_x.policy.workspace import WorkspaceSandbox, session_workspace

#: Roles that may never promote evidence, whatever the tool description says.
_READ_ONLY_ROLES = frozenset({"worker", "researcher", "extractor", "critic", "auditor"})


def principal_from_access(access: Any) -> Principal:
    """Translate an MCP ``AccessContext`` into a policy principal."""

    if access is None:
        return Principal.anonymous()
    actor = str(getattr(access, "actor", "") or "")
    role = str(getattr(access, "role", "") or "worker")
    authenticated = bool(getattr(access, "authenticated", False))
    transport = str(getattr(access, "transport", "native"))
    session_id = getattr(access, "session_id", None)
    kind = PrincipalKind.AGENT
    if role in {"operator", "reviewer", "human"} or actor.startswith(("operator:", "human:")):
        kind = PrincipalKind.HUMAN
    elif actor.startswith("service:") or role == "service":
        kind = PrincipalKind.SERVICE
    elif not authenticated and not actor:
        kind = PrincipalKind.ANONYMOUS
    return Principal(
        principal_id=actor or f"{role}-local",
        kind=kind,
        role=role,
        authenticated=authenticated,
        session_id=session_id,
        transport=transport,
        scopes=frozenset(getattr(access, "scopes", frozenset()) or ()),
        grants=frozenset(getattr(access, "grants", frozenset()) or ()),
        trust=_trust_of(getattr(access, "trust", None)),
    )


def _trust_of(value: Any) -> TrustTier:
    if isinstance(value, TrustTier):
        return value
    text = str(value or "").strip().lower()
    for tier in TrustTier:
        if text == tier.value:
            return tier
    return TrustTier.FIRST_PARTY


def enforce_tool_call(
    spec: Any,
    access: Any,
    *,
    arguments: Mapping[str, Any] | None = None,
    execution_id: str | None = None,
    destination: str | None = None,
    engine: PolicyEngine | None = None,
    enforce: bool = True,
) -> PolicyVerdict:
    """Gate one MCP tool invocation.

    The exposure's declared permission class chooses the action and capability; the
    exposure's data classification sets the sensitivity. An untrusted remote server can never
    reach a write action, whatever it advertises.
    """

    active = engine or default_engine()
    principal = principal_from_access(access)
    permission = getattr(spec, "permission", None)
    capability = Capability.from_permission(permission)
    action = _action_for(spec, capability)
    resource = Resource(
        kind="tool",
        name=str(getattr(spec, "name", "") or ""),
        version=str(getattr(spec, "tool_version", "") or ""),
        capability=capability,
        sensitivity=Sensitivity.from_classification(getattr(spec, "data_classification", None)),
        destination=destination or _declared_host(spec, arguments),
        trusted=False,
    )
    declared_service = str(getattr(spec, "service", "") or "")
    metadata: dict[str, Any] = {
        "tool": resource.name,
        "execution_id": execution_id,
        "egress": str(getattr(getattr(spec, "egress", None), "value", "") or ""),
        "service": declared_service,
    }
    if metadata["egress"] == "pinned_upstream":
        metadata["pinned_upstream"] = True
    if principal.trust is TrustTier.UNTRUSTED and action not in {"tool.call", "mcp.remote.call"}:
        raise PolicyDenied(
            f"an untrusted remote server may not perform {action!r}",
            reason=ReasonCode.REMOTE_MCP_UNTRUSTED,
            action=action,
        )
    request = PolicyRequest(
        action=action,
        principal=principal,
        resource=resource,
        approval_id=_approval_from_arguments(arguments),
        payload=dict(arguments or {}),
        metadata={key: value for key, value in metadata.items() if value is not None},
    )
    verdict = active.evaluate(request)
    if enforce and active.config.enforce and not verdict.allowed:
        raise _error_for(action, verdict)
    return verdict


def enforce_service_action(
    action: str,
    *,
    principal: Principal | None = None,
    capability: Capability = Capability.WRITE,
    sensitivity: Sensitivity = Sensitivity.INTERNAL,
    resource: str = "",
    project: str | None = None,
    service: str = "",
    approval_id: str | None = None,
    cost_usd: float = 0.0,
    tokens: int = 0,
    compute_minutes: float = 0.0,
    runner: str = "",
    payload: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    engine: PolicyEngine | None = None,
    enforce: bool = True,
) -> PolicyVerdict:
    """Gate one service-boundary action (promotion, submission, trusted write, compute)."""

    active = engine or default_engine()
    request = PolicyRequest(
        action=action,
        principal=principal or Principal.anonymous(),
        resource=Resource(
            kind="service",
            name=resource or action,
            capability=capability,
            sensitivity=sensitivity,
            project=project,
            trusted=capability is Capability.WRITE,
        ),
        approval_id=approval_id,
        cost_usd=float(cost_usd),
        tokens=int(tokens),
        compute_minutes=float(compute_minutes),
        payload=dict(payload or {}),
        metadata={
            **{key: value for key, value in dict(metadata or {}).items() if value is not None},
            **({"service": service} if service else {}),
            **({"runner": runner} if runner else {}),
        },
    )
    verdict = active.evaluate(request)
    if enforce and active.config.enforce and not verdict.allowed:
        raise _error_for(action, verdict)
    return verdict


def enforce_fetch(
    url: str,
    *,
    principal: Principal | None = None,
    redirect_chain: tuple[str, ...] | None = None,
    engine: PolicyEngine | None = None,
    enforce: bool = True,
) -> PolicyVerdict:
    """Gate an outbound fetch: allowlist, SSRF and every redirect hop."""

    active = engine or default_engine()
    request = PolicyRequest(
        action="web.fetch",
        principal=principal or Principal.anonymous(),
        resource=Resource(
            kind="url",
            name=url,
            capability=Capability.NETWORK,
            sensitivity=Sensitivity.PUBLIC,
            destination=url,
        ),
        metadata={"redirect_chain": list(redirect_chain or ())},
    )
    verdict = active.evaluate(request)
    if enforce and active.config.enforce and not verdict.allowed:
        raise _error_for("web.fetch", verdict)
    return verdict


def workspace_for(
    root: Path | str, session_id: str, *, principal: Principal | None = None
) -> WorkspaceSandbox:
    """The sandbox an agent may write to; an agent without a session has none."""

    actor = principal or Principal.anonymous()
    if actor.kind is PrincipalKind.AGENT and not session_id:
        raise WorkspaceViolation(
            "an agent writes only inside a session workspace, and this call has no session",
            reason=ReasonCode.WORKSPACE_ESCAPE,
            action="artifact.write",
        )
    return session_workspace(Path(root), session_id)


def enforce_path(
    root: Path | str,
    session_id: str,
    relative: str | Path,
    *,
    mode: str = "read",
    principal: Principal | None = None,
    engine: PolicyEngine | None = None,
) -> Path:
    """Resolve a workspace path and record the decision that allowed it."""

    action = "artifact.write" if mode == "write" else "dataset.inspect"
    enforce_service_action(
        action,
        principal=principal or Principal.anonymous(),
        capability=Capability.WRITE if mode == "write" else Capability.READ,
        resource=str(relative),
        engine=engine,
    )
    return workspace_for(root, session_id, principal=principal).resolve(relative, mode=mode)


def agent_for_session(role: str, session_id: str, *, task_id: str | None = None) -> Principal:
    """The principal an agent worker acts as."""

    return Principal.agent(role, session_id=session_id, task_id=task_id)


#: How a harness tool risk maps onto a capability. The harness vocabulary predates the
#: central layer; this is the one place the two are related.
_RISK_CAPABILITY = {
    "read_only": Capability.READ,
    "staged_write": Capability.WRITE,
    "governance_gated": Capability.WRITE,
    "expensive_compute": Capability.COMPUTE,
    "external_submission": Capability.NETWORK,
    "destructive": Capability.DESTRUCTIVE,
}


def action_for_tool(tool_name: str, *, risk: Any = None, network: bool = False) -> str:
    """The policy action for a harness tool call (name first, then risk class)."""

    risk_value = str(getattr(risk, "value", risk) or "read_only")
    capability = _RISK_CAPABILITY.get(risk_value, Capability.READ)
    if tool_name.endswith(("apply_claim", "claims.apply")):
        return "claim.stage"
    if tool_name.endswith(("review_claim", "claims.review", "approve_memory", "approve_job")):
        return "claim.review"
    if tool_name.startswith("hpc.submit"):
        return "hpc.submit" if risk_value == "external_submission" else "compute.local"
    if tool_name.startswith(("ml.", "compute.")) and capability is Capability.COMPUTE:
        return "ml.train"
    if capability is Capability.READ:
        return "tool.call"
    if capability is Capability.WRITE:
        return "proposal.write"
    if capability is Capability.COMPUTE:
        return "compute.local"
    if capability is Capability.NETWORK:
        return "external.submit"
    return "db.destructive"


def engine_denial_for_tool(
    tool_name: str,
    *,
    risk: Any = None,
    network: bool = False,
    session_id: str | None = None,
    role: str = "engine",
    service: str = "",
    engine: PolicyEngine | None = None,
) -> PolicyVerdict | None:
    """A harness run is a model-backed agent: ask the engine only for denials.

    Approval and budget requirements stay with :class:`enzyme_x.harness.policy.HarnessPolicy`,
    which already owns the run's step-keyed approvals. What this adds is the part a run's own
    approvals must never be able to buy: a tool an agent may not use at all.
    """

    active = engine or default_engine()
    action = action_for_tool(tool_name, risk=risk, network=network)
    risk_value = str(getattr(risk, "value", risk) or "read_only")
    capability = _RISK_CAPABILITY.get(risk_value, Capability.READ)
    request = PolicyRequest(
        action=action,
        principal=Principal.agent(role, session_id=session_id),
        resource=Resource(kind="tool", name=tool_name, capability=capability),
        metadata={"tool": tool_name, **({"service": service} if service else {})},
    )
    verdict = active.evaluate(request)
    return None if verdict.allowed else verdict


def _action_for(spec: Any, capability: Capability) -> str:
    """Name the policy action for one exposure.

    Precedence: named governance operations first (they carry human-only rules), then the
    capability the exposure declares. A tool cannot pick a weaker action by renaming itself,
    because the capability comes from the exposure's declared permission class.
    """

    name = str(getattr(spec, "name", "") or "")
    if name.endswith(("apply_claim", "claims.apply")):
        return "claim.stage"
    if name.endswith(("review_claim", "claims.review", "approve_memory", "approve_job")):
        return "claim.review"
    if name in {"evidence.ingest", "evidence.promote"}:
        return "evidence.promote"
    if name.startswith("hpc.submit"):
        return "hpc.submit"
    if name.startswith("ml.locked_test") or name.endswith("evaluate_locked_test"):
        return "locked_test.evaluate"
    if name.endswith(("promote_model", "model.promote")):
        return "model.promote"
    if capability is Capability.DESTRUCTIVE:
        return "db.destructive"
    if capability is Capability.WRITE:
        return "proposal.write"
    if capability is Capability.NETWORK:
        return "web.fetch"
    if capability is Capability.COMPUTE:
        return "compute.local"
    return "tool.call"


def _declared_host(spec: Any, arguments: Mapping[str, Any] | None) -> str | None:
    pinned = tuple(getattr(spec, "pinned_hosts", ()) or ())
    if pinned:
        return f"https://{pinned[0]}"
    for key in ("url", "uri", "href", "endpoint"):
        value = (arguments or {}).get(key)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    return None


def _approval_from_arguments(arguments: Mapping[str, Any] | None) -> str | None:
    for key in ("approval_id", "approval_ref", "approval"):
        value = (arguments or {}).get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, Mapping):
            reference = value.get("reference") or value.get("approval_id")
            if reference:
                return str(reference)
    return None


def _error_for(action: str, verdict: PolicyVerdict) -> PolicyError:
    message = f"{action}: {verdict.explanation}"
    details = {
        "action": action,
        "reason": verdict.reason.value,
        "requirements": list(verdict.requirements),
    }
    if verdict.needs_approval:
        return ApprovalRequired(
            message,
            reason=verdict.reason,
            action=action,
            requirements=verdict.requirements,
            details=details,
            decision_id=verdict.decision_id,
        )
    return PolicyDenied(
        message,
        reason=verdict.reason,
        action=action,
        requirements=verdict.requirements,
        details=details,
        decision_id=verdict.decision_id,
    )


__all__ = [
    "action_for_tool",
    "agent_for_session",
    "engine_denial_for_tool",
    "enforce_fetch",
    "enforce_path",
    "enforce_service_action",
    "enforce_tool_call",
    "principal_from_access",
    "workspace_for",
]
