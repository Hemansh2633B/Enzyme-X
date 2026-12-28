"""Central policy and security layer (Milestone 11).

Everything that grants or refuses an action lives in this package. Call sites describe
*what* they want to do — an action name, a principal, a resource — and get a decision with a
reason code, a set of requirements and an audit record. Prompts, rosters, tool descriptions
and retrieved documents are never policy inputs.

Layers, in the order a call meets them::

    tool call  ──► bridge.enforce_tool_call ──┐
    service    ──► services.gate_*        ──┼──► PolicyEngine.evaluate ──► verdict + audit
    network    ──► bridge.enforce_fetch    ──┤
    filesystem ──► workspace.WorkspaceSandbox┘

Support modules: :mod:`~enzyme_x.policy.network` (SSRF, allowlists, redirects),
:mod:`~enzyme_x.policy.workspace` (sandbox, registered runners),
:mod:`~enzyme_x.policy.untrusted` (injection inspection and labelling), and
:mod:`~enzyme_x.policy.audit` (append-only, hash-chained, redacted decision log).
"""

from enzyme_x.policy.audit import (
    JsonlPolicyAuditSink,
    MemoryPolicyAuditSink,
    NullPolicyAuditSink,
    PolicyAuditSink,
    build_record,
    iter_decisions,
    redact,
)
from enzyme_x.policy.bridge import (
    agent_for_session,
    enforce_fetch,
    enforce_path,
    enforce_service_action,
    enforce_tool_call,
    principal_from_access,
    workspace_for,
)
from enzyme_x.policy.contracts import (
    PolicyRecord,
    PolicyRequest,
    PolicyVerdict,
    Principal,
    Resource,
)
from enzyme_x.policy.defaults import (
    AGENT_FORBIDDEN_ACTIONS,
    DEFAULT_RULES,
    PolicyConfig,
    Rule,
    describe_defaults,
    rule_for,
    rules_by_action,
)
from enzyme_x.policy.engine import POLICY_VERSION, PolicyEngine, default_engine, set_default_engine
from enzyme_x.policy.network import EgressPolicy
from enzyme_x.policy.semantics import (
    ApprovalRequired,
    Capability,
    NetworkBlocked,
    PolicyDecision,
    PolicyDenied,
    PolicyError,
    PrincipalKind,
    ReasonCode,
    Sensitivity,
    TrustTier,
    WorkspaceViolation,
)
from enzyme_x.policy.untrusted import (
    InjectionFinding,
    UntrustedContent,
    inspect,
    neutralise,
    scan,
    summarise,
    wrap_mapping,
    wrapped,
)
from enzyme_x.policy.workspace import (
    RegisteredRunner,
    RunnerRegistry,
    WorkspaceSandbox,
    session_workspace,
)

__all__ = [
    "AGENT_FORBIDDEN_ACTIONS",
    "DEFAULT_RULES",
    "POLICY_VERSION",
    "ApprovalRequired",
    "Capability",
    "EgressPolicy",
    "InjectionFinding",
    "JsonlPolicyAuditSink",
    "MemoryPolicyAuditSink",
    "NetworkBlocked",
    "NullPolicyAuditSink",
    "PolicyAuditSink",
    "PolicyConfig",
    "PolicyDecision",
    "PolicyDenied",
    "PolicyEngine",
    "PolicyError",
    "PolicyRecord",
    "PolicyRequest",
    "PolicyVerdict",
    "Principal",
    "PrincipalKind",
    "ReasonCode",
    "RegisteredRunner",
    "Resource",
    "Rule",
    "RunnerRegistry",
    "Sensitivity",
    "TrustTier",
    "UntrustedContent",
    "WorkspaceSandbox",
    "WorkspaceViolation",
    "agent_for_session",
    "build_record",
    "default_engine",
    "describe_defaults",
    "enforce_fetch",
    "enforce_path",
    "enforce_service_action",
    "enforce_tool_call",
    "inspect",
    "iter_decisions",
    "neutralise",
    "principal_from_access",
    "redact",
    "rule_for",
    "rules_by_action",
    "scan",
    "session_workspace",
    "set_default_engine",
    "summarise",
    "workspace_for",
    "wrap_mapping",
    "wrapped",
]
