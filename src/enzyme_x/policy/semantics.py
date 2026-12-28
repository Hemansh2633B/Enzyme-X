"""Vocabulary for the central policy layer (Milestone 11).

Policy is decided in code at tool and service boundaries. Nothing here reads a prompt:
a decision is a function of the *principal*, the *action*, the *resource* and the declared
context, and it is recorded before the action runs.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.harness.contracts import GateDecision


class PrincipalKind(str, Enum):
    """Who is asking."""

    HUMAN = "human"
    """An operator or reviewer at a human surface (CLI, API with credentials)."""

    AGENT = "agent"
    """A model-backed worker. Never trusted to promote evidence or change partitions."""

    SERVICE = "service"
    """Internal code acting for a longer-lived job (scheduler, worker process)."""

    ANONYMOUS = "anonymous"
    """No identity at all. Read-only, public resources only."""

    @property
    def is_human(self) -> bool:
        return self is PrincipalKind.HUMAN

    @property
    def is_agent(self) -> bool:
        return self is PrincipalKind.AGENT


class Capability(str, Enum):
    """What an action does to the world."""

    READ = "read"
    WRITE = "write"
    NETWORK = "network"
    COMPUTE = "compute"
    DESTRUCTIVE = "destructive"

    @classmethod
    def from_permission(cls, permission: Any) -> Capability:
        """Map an MCP ``PermissionClass`` onto a capability."""

        value = getattr(permission, "value", permission)
        try:
            return cls(str(value))
        except ValueError:
            return cls.READ


class Sensitivity(int, Enum):
    """How far a resource's contents may travel. Higher is stricter."""

    PUBLIC = 0
    INTERNAL = 1
    SENSITIVE = 2
    RESTRICTED = 3
    SECRET = 4

    @classmethod
    def from_classification(cls, classification: Any) -> Sensitivity:
        """Map an MCP ``DataClassification`` onto a sensitivity tier."""

        value = str(getattr(classification, "value", classification)).lower()
        mapping = {
            "public": cls.PUBLIC,
            "internal": cls.INTERNAL,
            "sensitive": cls.SENSITIVE,
            "restricted": cls.RESTRICTED,
            "secret": cls.SECRET,
        }
        return mapping.get(value, cls.RESTRICTED)

    def at_most(self, other: Sensitivity) -> bool:
        return self.value <= other.value


class TrustTier(str, Enum):
    """How far a remote MCP server may be trusted."""

    FIRST_PARTY = "first_party"
    """Shipped with Enzyme-X; its results still count as untrusted data."""

    OPERATOR = "operator"
    """Configured by the operator; read-only results, no writes, no approvals."""

    UNTRUSTED = "untrusted"
    """Discovered remotely. Data only: never instructions, never a write."""


class ReasonCode(str, Enum):
    """Every denial or approval requirement carries one of these."""

    ALLOWED = "allowed"
    ALLOWED_WITH_APPROVAL = "allowed_with_approval"
    ANONYMOUS_READ_ONLY = "anonymous_read_only"
    ROLE_NOT_PERMITTED = "role_not_permitted"
    PRINCIPAL_NOT_PERMITTED = "principal_not_permitted"
    CAPABILITY_DENIED = "capability_denied"
    SENSITIVITY_DENIED = "sensitivity_denied"
    DESTRUCTIVE_DENIED = "destructive_denied"
    TRUSTED_WRITE_DENIED = "trusted_write_denied"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_NOT_RECOGNISED = "approval_not_recognised"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PROJECT_SCOPE_MISMATCH = "project_scope_mismatch"
    MODEL_NOT_ALLOWED = "model_not_allowed"
    DESTINATION_NOT_ALLOWED = "destination_not_allowed"
    SSRF_BLOCKED = "ssrf_blocked"
    REDIRECT_BLOCKED = "redirect_blocked"
    WORKSPACE_ESCAPE = "workspace_escape"
    LOCKED_TEST_DENIED = "locked_test_denied"
    SHELL_DENIED = "shell_denied"
    REGISTERED_RUNNER_REQUIRED = "registered_runner_required"
    PACKAGE_INSTALL_DENIED = "package_install_denied"
    REMOTE_MCP_UNTRUSTED = "remote_mcp_untrusted"
    SECRET_IN_PAYLOAD = "secret_in_payload"  # noqa: S105 - a reason code, not a secret
    UNKNOWN_ACTION = "unknown_action"
    QUOTA_EXCEEDED = "quota_exceeded"


#: Reasons that are closures, not temporary states: a retry cannot succeed.
FINAL_REASONS = frozenset({ReasonCode.UNKNOWN_ACTION, ReasonCode.DESTRUCTIVE_DENIED})


class PolicyError(EnzymeXError):
    """Base class for a policy refusal."""

    def __init__(
        self,
        message: str,
        *,
        reason: ReasonCode,
        action: str = "",
        requirements: tuple[str, ...] = (),
        details: dict[str, Any] | None = None,
        decision_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})
        self.reason = reason
        self.action = action
        self.requirements = tuple(requirements)
        self.decision_id = decision_id


class PolicyDenied(PolicyError):
    """The action is refused. No retry by the same principal will change that."""


class ApprovalRequired(PolicyError):
    """The action needs a named human approval that this principal does not hold."""


class WorkspaceViolation(PolicyDenied):
    """A filesystem request escaped the session workspace."""


class NetworkBlocked(PolicyDenied):
    """A URL or redirect was refused (SSRF, allowlist, scheme)."""


class PolicyDecision(str, Enum):
    """Outcome of one evaluation."""

    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


def as_gate(verdict: Any) -> GateDecision:
    """Translate an engine verdict into the repository's existing gate vocabulary."""

    if verdict.allowed:
        return GateDecision.ALLOW
    if verdict.decision is PolicyDecision.REQUIRE_APPROVAL:
        return GateDecision.REQUIRE_APPROVAL
    return GateDecision.DENY
