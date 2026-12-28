"""Typed request and record contracts for the policy layer.

The engine is a pure function of these objects: no prompt, no model output and no tool
result participates in a decision. :class:`PolicyRecord` is what the audit log stores.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from enzyme_x.policy.semantics import (
    Capability,
    PolicyDecision,
    PrincipalKind,
    ReasonCode,
    Sensitivity,
    TrustTier,
)


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))


@dataclass(frozen=True)
class Principal:
    """The identity a decision is made for.

    A principal carries *claims* (who it is, which session, what it may touch). It can never
    carry a permission: permissions come from the rule table.
    """

    principal_id: str
    kind: PrincipalKind = PrincipalKind.AGENT
    role: str = "worker"
    authenticated: bool = False
    session_id: str | None = None
    task_id: str | None = None
    project: str | None = None
    #: Approval references this principal holds (``hpc.submit:job-1``, ``ml_training:wf-…``).
    approvals: frozenset[str] = field(default_factory=frozenset)
    scopes: frozenset[str] = field(default_factory=frozenset)
    grants: frozenset[str] = field(default_factory=frozenset)
    transport: str = "native"
    model: str | None = None
    provider: str | None = None
    trust: TrustTier = TrustTier.FIRST_PARTY

    # -- constructors -----------------------------------------------------
    @classmethod
    def operator(cls, name: str, *, project: str | None = None) -> Principal:
        return cls(
            principal_id=name or "operator",
            kind=PrincipalKind.HUMAN,
            role="operator",
            authenticated=True,
            project=project,
        )

    @classmethod
    def reviewer(cls, name: str, *, project: str | None = None) -> Principal:
        return cls(
            principal_id=name or "reviewer",
            kind=PrincipalKind.HUMAN,
            role="reviewer",
            authenticated=True,
            project=project,
        )

    @classmethod
    def agent(
        cls,
        role: str,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        project: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        approvals: frozenset[str] = frozenset(),
    ) -> Principal:
        return cls(
            principal_id=f"agent:{role}",
            kind=PrincipalKind.AGENT,
            role=role,
            session_id=session_id,
            task_id=task_id,
            project=project,
            model=model,
            provider=provider,
            approvals=approvals,
        )

    @classmethod
    def anonymous(cls) -> Principal:
        return cls(principal_id="anonymous", kind=PrincipalKind.ANONYMOUS, role="anonymous")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Principal:
        """Build a principal from an API/CLI payload (never from retrieved text)."""

        kind = str(payload.get("kind") or "agent")
        try:
            principal_kind = PrincipalKind(kind)
        except ValueError:
            principal_kind = PrincipalKind.ANONYMOUS
        name = str(payload.get("principal_id") or payload.get("actor") or "")
        if principal_kind is PrincipalKind.HUMAN and not name:
            name = "operator"
        if principal_kind is PrincipalKind.AGENT:
            return cls.agent(
                str(payload.get("role") or "worker"),
                session_id=payload.get("session_id"),
                task_id=payload.get("task_id"),
                project=payload.get("project"),
                model=payload.get("model"),
                provider=payload.get("provider"),
            )
        return cls(
            principal_id=name or principal_kind.value,
            kind=principal_kind,
            role=str(payload.get("role") or principal_kind.value),
            authenticated=bool(payload.get("authenticated", principal_kind.is_human)),
            session_id=payload.get("session_id"),
            task_id=payload.get("task_id"),
            project=payload.get("project"),
            approvals=frozenset(str(item) for item in payload.get("approvals") or ()),
            scopes=frozenset(str(item) for item in payload.get("scopes") or ()),
            grants=frozenset(str(item) for item in payload.get("grants") or ()),
            transport=str(payload.get("transport") or "native"),
            model=payload.get("model"),
            provider=payload.get("provider"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "principal_id": self.principal_id,
            "kind": self.kind.value,
            "role": self.role,
            "authenticated": self.authenticated,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "project": self.project,
            "approvals": sorted(self.approvals),
            "scopes": sorted(self.scopes),
            "grants": sorted(self.grants),
            "transport": self.transport,
            "model": self.model,
            "provider": self.provider,
            "trust": self.trust.value,
        }


@dataclass(frozen=True)
class Resource:
    """What is being touched."""

    kind: str = "generic"
    name: str = ""
    version: str | None = None
    capability: Capability = Capability.READ
    sensitivity: Sensitivity = Sensitivity.INTERNAL
    project: str | None = None
    #: For a network resource: the URL/host about to be contacted.
    destination: str | None = None
    #: True when the resource is a *trusted* record (Experiment, promoted claim, memory).
    trusted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "version": self.version,
            "capability": self.capability.value,
            "sensitivity": self.sensitivity.value,
            "project": self.project,
            "destination": self.destination,
            "trusted": self.trusted,
        }


@dataclass(frozen=True)
class PolicyRequest:
    """Everything one decision depends on."""

    action: str
    principal: Principal
    resource: Resource = field(default_factory=Resource)
    #: Approval reference the caller believes covers this action.
    approval_id: str | None = None
    #: Declared spend for this action, checked against the configured caps.
    cost_usd: float = 0.0
    tokens: int = 0
    compute_minutes: float = 0.0
    payload: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        return hashlib.sha256(
            _canonical(
                {
                    "action": self.action,
                    "principal": self.principal.principal_id,
                    "resource": self.resource.to_dict(),
                    "approval_id": self.approval_id,
                }
            ).encode("utf-8")
        ).hexdigest()[:32]


@dataclass(frozen=True)
class PolicyVerdict:
    """The decision, with the reason a log can keep and a caller can act on."""

    decision: PolicyDecision
    reason: ReasonCode
    explanation: str
    rule: str = ""
    requirements: tuple[str, ...] = ()
    obligations: tuple[str, ...] = ()
    approval_id: str | None = None
    decision_id: str | None = None

    @property
    def allowed(self) -> bool:
        return self.decision is PolicyDecision.ALLOW

    @property
    def needs_approval(self) -> bool:
        return self.decision is PolicyDecision.REQUIRE_APPROVAL

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reason": self.reason.value,
            "explanation": self.explanation,
            "rule": self.rule,
            "requirements": list(self.requirements),
            "obligations": list(self.obligations),
            "approval_id": self.approval_id,
            "decision_id": self.decision_id,
        }


@dataclass(frozen=True)
class PolicyRecord:
    """One append-only audit entry.

    ``arguments_digest`` is a hash, never the payload: the log must not become a copy of
    private data. Free text passes through redaction before it is stored.
    """

    decision_id: str
    timestamp: str
    principal_id: str
    principal_kind: str
    role: str
    action: str
    tool: str
    tool_version: str
    capability: str
    sensitivity: str
    destination: str
    project: str
    session_id: str
    task_id: str
    decision: str
    reason: str
    explanation: str
    requirements: tuple[str, ...] = ()
    approval_id: str | None = None
    execution_id: str | None = None
    arguments_digest: str | None = None
    policy_version: str = "1"
    prev_hash: str = ""
    hash: str = ""

    def body(self) -> dict[str, Any]:
        payload = {
            "decision_id": self.decision_id,
            "timestamp": self.timestamp,
            "principal_id": self.principal_id,
            "principal_kind": self.principal_kind,
            "role": self.role,
            "action": self.action,
            "tool": self.tool,
            "tool_version": self.tool_version,
            "capability": self.capability,
            "sensitivity": self.sensitivity,
            "destination": self.destination,
            "project": self.project,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "decision": self.decision,
            "reason": self.reason,
            "explanation": self.explanation,
            "requirements": list(self.requirements),
            "approval_id": self.approval_id,
            "execution_id": self.execution_id,
            "arguments_digest": self.arguments_digest,
            "policy_version": self.policy_version,
            "prev_hash": self.prev_hash,
        }
        return payload

    def with_hash(self) -> PolicyRecord:
        digest = hashlib.sha256(_canonical(self.body()).encode("utf-8")).hexdigest()
        return PolicyRecord(**{**self.__dict__, "hash": digest})

    def verify(self) -> bool:
        return (
            bool(self.hash)
            and self.hash == hashlib.sha256(_canonical(self.body()).encode("utf-8")).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "hash": self.hash}
