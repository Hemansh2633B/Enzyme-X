"""The policy engine.

One function decides, and it reads only typed inputs: the principal, the action, the
resource, the declared spend and the approval reference. Prompt text, model output and tool
results are not inputs. A decision is written to the audit log before the caller acts on it.

Order of evaluation (first hit wins, and every hit is recorded):

1. unknown action → deny (no implicit allow anywhere);
2. principal kind / role allowed by the rule;
3. capability allowed by the rule;
4. sensitivity within the rule ceiling and the principal's ceiling;
5. destructive capability → deny for anything but a human;
6. trusted write → deny for anything but a human;
7. project scope matches the principal's project;
8. model/provider allowlist;
9. destination allowlist + SSRF for network actions;
10. spend against the configured caps;
11. approval (allow when held, require when not);
12. registered-runner and proposal-service routing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from enzyme_x.policy.audit import (
    MemoryPolicyAuditSink,
    PolicyAuditSink,
    build_record,
    redact,
)
from enzyme_x.policy.contracts import (
    PolicyRecord,
    PolicyRequest,
    PolicyVerdict,
    Principal,
    Resource,
)
from enzyme_x.policy.defaults import (
    PolicyConfig,
    Rule,
    rules_by_action,
)
from enzyme_x.policy.network import EgressPolicy
from enzyme_x.policy.semantics import (
    Capability,
    PolicyDecision,
    PolicyDenied,
    PrincipalKind,
    ReasonCode,
    Sensitivity,
)

POLICY_VERSION = "1"


def _verdict(
    decision: PolicyDecision,
    reason: ReasonCode,
    explanation: str,
    *,
    rule: str = "",
    requirements: Iterable[str] = (),
    obligations: Iterable[str] = (),
    approval_id: str | None = None,
) -> PolicyVerdict:
    return PolicyVerdict(
        decision=decision,
        reason=reason,
        explanation=explanation,
        rule=rule,
        requirements=tuple(requirements),
        obligations=tuple(obligations),
        approval_id=approval_id,
    )


def _allow(explanation: str, *, rule: str, obligations: Iterable[str] = ()) -> PolicyVerdict:
    return _verdict(
        PolicyDecision.ALLOW, ReasonCode.ALLOWED, explanation, rule=rule, obligations=obligations
    )


def _deny(
    reason: ReasonCode, explanation: str, *, rule: str = "", requirements: Iterable[str] = ()
) -> PolicyVerdict:
    return _verdict(PolicyDecision.DENY, reason, explanation, rule=rule, requirements=requirements)


def _kind_reason(action: str, principal: Principal, rule: Rule) -> ReasonCode:
    """Say *why* a principal is refused, not just that it is."""

    locked = action.startswith("locked_test") or action == "test_partition.write"
    if locked and principal.kind is PrincipalKind.AGENT:
        return ReasonCode.LOCKED_TEST_DENIED
    if action == "db.destructive" and principal.kind is PrincipalKind.AGENT:
        return ReasonCode.DESTRUCTIVE_DENIED
    if action == "package.install" and principal.kind is PrincipalKind.AGENT:
        return ReasonCode.PACKAGE_INSTALL_DENIED
    if action == "shell.exec":
        return ReasonCode.SHELL_DENIED
    if rule.roles is not None and principal.kind in rule.kinds:
        return ReasonCode.ROLE_NOT_PERMITTED
    return ReasonCode.PRINCIPAL_NOT_PERMITTED


def _needs_approval(explanation: str, *, rule: str, requirements: Iterable[str]) -> PolicyVerdict:
    return _verdict(
        PolicyDecision.REQUIRE_APPROVAL,
        ReasonCode.APPROVAL_REQUIRED,
        explanation,
        rule=rule,
        requirements=requirements,
    )


@dataclass
class PolicyEngine:
    """Evaluate policy requests and record every decision."""

    rules: Mapping[str, Rule] = field(default_factory=rules_by_action)
    config: PolicyConfig = field(default_factory=PolicyConfig)
    audit: PolicyAuditSink = field(default_factory=MemoryPolicyAuditSink)
    version: str = POLICY_VERSION

    # -- construction -----------------------------------------------------
    @classmethod
    def from_settings(cls, settings: Any, *, audit: PolicyAuditSink | None = None) -> PolicyEngine:
        config = PolicyConfig.from_settings(settings)
        sink = audit
        if sink is None:
            path = config.audit_path
            if path:
                from enzyme_x.policy.audit import JsonlPolicyAuditSink

                sink = JsonlPolicyAuditSink(Path(path))
            else:
                sink = MemoryPolicyAuditSink()
        return cls(config=config, audit=sink)

    # -- entry point ------------------------------------------------------
    def evaluate(self, request: PolicyRequest) -> PolicyVerdict:
        """Decide, record, return. Recording happens whether the answer is yes or no."""

        verdict = self._decide(request)
        record = build_record(
            principal=request.principal,
            action=request.action,
            verdict=verdict,
            tool=str(request.resource.name or request.metadata.get("tool") or ""),
            tool_version=str(request.resource.version or ""),
            capability=request.resource.capability,
            sensitivity=request.resource.sensitivity,
            destination=str(request.resource.destination or ""),
            approval_id=verdict.approval_id or request.approval_id,
            execution_id=str(request.metadata.get("execution_id") or "") or None,
            arguments=request.payload or None,
            project=str(request.resource.project or request.principal.project or ""),
            decision_id=self._decision_id(request),
        )
        self._record(record)
        return PolicyVerdict(
            decision=verdict.decision,
            reason=verdict.reason,
            explanation=verdict.explanation,
            rule=verdict.rule,
            requirements=verdict.requirements,
            obligations=verdict.obligations,
            approval_id=verdict.approval_id,
            decision_id=record.decision_id,
        )

    def require(self, request: PolicyRequest) -> PolicyVerdict:
        """Evaluate and raise the typed error a caller must handle."""

        verdict = self.evaluate(request)
        if verdict.allowed:
            return verdict
        message = f"{request.action}: {verdict.explanation}"
        details = {
            "action": request.action,
            "reason": verdict.reason.value,
            "requirements": list(verdict.requirements),
        }
        if verdict.needs_approval:
            from enzyme_x.policy.semantics import ApprovalRequired

            raise ApprovalRequired(
                message,
                reason=verdict.reason,
                action=request.action,
                requirements=verdict.requirements,
                details=details,
                decision_id=verdict.decision_id,
            )
        raise PolicyDenied(
            message,
            reason=verdict.reason,
            action=request.action,
            requirements=verdict.requirements,
            details=details,
            decision_id=verdict.decision_id,
        )

    # -- the decision itself ---------------------------------------------
    def _decide(self, request: PolicyRequest) -> PolicyVerdict:  # noqa: C901 - a policy table
        action = (request.action or "").strip()
        principal = request.principal
        resource = request.resource
        rule = self.rules.get(action)
        if rule is None:
            return _deny(
                ReasonCode.UNKNOWN_ACTION,
                f"no rule permits {action!r}; a missing rule is a denial, never an implicit allow",
            )

        # 2. principal kind and role
        if not rule.allows(principal.kind, principal.role):
            reason = _kind_reason(action, principal, rule)
            if reason is ReasonCode.PRINCIPAL_NOT_PERMITTED and rule.trusted_write:
                reason = ReasonCode.TRUSTED_WRITE_DENIED
            if reason is ReasonCode.TRUSTED_WRITE_DENIED:
                explanation = (
                    f"{action!r} changes a trusted record and is reserved for a named human; "
                    f"an agent may propose it, never perform it"
                )
                requirements: tuple[str, ...] = ("human_approval",)
            else:
                explanation = (
                    f"{principal.kind.value} principal {principal.principal_id!r} "
                    f"(role {principal.role!r}) may not perform {action!r}"
                )
                requirements = ()
            return _deny(reason, explanation, rule=action, requirements=requirements)

        # 3. capability
        if not rule.accepts(resource.capability):
            return _deny(
                ReasonCode.CAPABILITY_DENIED,
                f"{action!r} declares capability {rule.capability.value!r} but the call asks "
                f"for {resource.capability.value!r}",
                rule=action,
            )

        # 4. sensitivity: the rule ceiling and the principal ceiling
        if not resource.sensitivity.at_most(rule.max_sensitivity):
            return _deny(
                ReasonCode.SENSITIVITY_DENIED,
                f"{action!r} may touch up to {rule.max_sensitivity.name.lower()} data; the "
                f"resource is {resource.sensitivity.name.lower()}",
                rule=action,
            )
        if principal.kind is PrincipalKind.AGENT and not resource.sensitivity.at_most(
            Sensitivity.INTERNAL
        ):
            return _deny(
                ReasonCode.SENSITIVITY_DENIED,
                "an agent may not read sensitive or restricted data",
                rule=action,
            )
        if (
            self.config.require_authenticated_writes
            and resource.capability in {Capability.WRITE, Capability.DESTRUCTIVE}
            and not principal.authenticated
            and principal.kind is not PrincipalKind.AGENT
        ):
            return _deny(
                ReasonCode.PRINCIPAL_NOT_PERMITTED,
                "writes require an authenticated principal",
                rule=action,
                requirements=("authentication",),
            )

        # 5. destructive
        destructive = resource.capability is Capability.DESTRUCTIVE
        if destructive and principal.kind is not PrincipalKind.HUMAN:
            return _deny(
                ReasonCode.DESTRUCTIVE_DENIED,
                f"{action!r} is destructive and is denied to {principal.kind.value} principals",
                rule=action,
            )

        # 6. trusted writes
        if rule.trusted_write and principal.kind is not PrincipalKind.HUMAN:
            return _deny(
                ReasonCode.TRUSTED_WRITE_DENIED,
                f"{action!r} writes a trusted record; only a named human may do that",
                rule=action,
            )

        # 7. project scope
        project = resource.project or principal.project
        if (
            rule.project_scoped
            and self.config.project
            and project
            and project != self.config.project
        ):
            return _deny(
                ReasonCode.PROJECT_SCOPE_MISMATCH,
                f"project {project!r} is outside this deployment's scope ({self.config.project!r})",
                rule=action,
            )

        # 8. model / provider
        model_verdict = self._check_model(request)
        if model_verdict is not None:
            return model_verdict

        # 9. destination
        if rule.network or resource.capability is Capability.NETWORK:
            destination_verdict = self._check_destination(request)
            if destination_verdict is not None:
                return destination_verdict

        # 10. spend
        spent = self._check_budget(request)
        if spent is not None:
            return spent

        # 12. required routing (a proposal service or a registered runner)
        if rule.allowed_services:
            service = str(request.metadata.get("service") or "")
            if service not in rule.allowed_services:
                routes = sorted(rule.allowed_services)
                return _deny(
                    ReasonCode.CAPABILITY_DENIED,
                    f"{action!r} is only allowed through {routes}; "
                    f"got {service or 'a direct call'}",
                    rule=action,
                    requirements=tuple(f"service:{item}" for item in routes),
                )
        if rule.requires_registered_runner:
            runner = str(request.metadata.get("runner") or "")
            if not runner:
                return _deny(
                    ReasonCode.REGISTERED_RUNNER_REQUIRED,
                    f"{action!r} needs a registered runner; arbitrary commands are not allowed",
                    rule=action,
                )

        # 11. approval
        if rule.requires_approval:
            if self._approval_held(request, rule):
                return _verdict(
                    PolicyDecision.ALLOW,
                    ReasonCode.ALLOWED_WITH_APPROVAL,
                    f"{action!r} is covered by approval {request.approval_id!r}",
                    rule=action,
                    approval_id=request.approval_id,
                )
            prefix = rule.approval_prefix or action
            if request.approval_id:
                return _verdict(
                    PolicyDecision.DENY,
                    ReasonCode.APPROVAL_NOT_RECOGNISED,
                    f"approval {request.approval_id!r} is not held by this principal; a "
                    f"reference written in a request, prompt or document is never an approval",
                    rule=action,
                    requirements=(f"approval:{prefix}",),
                )
            return _needs_approval(
                f"{action!r} needs a named human approval ({prefix}:<id>) that this principal "
                f"does not hold; nothing was submitted",
                rule=action,
                requirements=(f"approval:{prefix}",),
            )

        # -- allowed -------------------------------------------------------
        reason = (
            ReasonCode.ANONYMOUS_READ_ONLY
            if principal.kind is PrincipalKind.ANONYMOUS
            else ReasonCode.ALLOWED
        )
        return _verdict(
            PolicyDecision.ALLOW,
            reason,
            f"{action!r} is permitted for {principal.kind.value} {principal.principal_id!r}",
            rule=action,
        )

    # -- dimension checks -------------------------------------------------
    def _check_model(self, request: PolicyRequest) -> PolicyVerdict | None:
        model = request.principal.model or str(request.metadata.get("model") or "")
        provider = request.principal.provider or str(request.metadata.get("provider") or "")
        if model and self.config.allowed_models and model not in self.config.allowed_models:
            return _deny(
                ReasonCode.MODEL_NOT_ALLOWED,
                f"model {model!r} is not on the deployment allowlist",
                rule=request.action,
            )
        if (
            provider
            and self.config.allowed_providers
            and provider not in self.config.allowed_providers
        ):
            return _deny(
                ReasonCode.MODEL_NOT_ALLOWED,
                f"provider {provider!r} is not on the deployment allowlist",
                rule=request.action,
            )
        return None

    def _check_destination(self, request: PolicyRequest) -> PolicyVerdict | None:
        destination = request.resource.destination
        if not destination:
            return None
        pinned = request.metadata.get("pinned_upstream") is True
        egress = EgressPolicy(
            allowed_domains=self.config.allowed_domains,
            require_allowlist=not pinned,
            resolve=not pinned,
        )
        try:
            egress.check(destination)
        except Exception as exc:  # NetworkBlocked
            reason = getattr(exc, "reason", ReasonCode.DESTINATION_NOT_ALLOWED)
            return _deny(
                reason,
                str(getattr(exc, "message", exc)),
                rule=request.action,
            )
        chain = request.metadata.get("redirect_chain") or ()
        if chain:
            try:
                egress.check_redirects([destination, *[str(hop) for hop in chain]])
            except Exception as exc:  # NetworkBlocked
                return _deny(
                    ReasonCode.REDIRECT_BLOCKED,
                    str(getattr(exc, "message", exc)),
                    rule=request.action,
                )
        return None

    def _check_budget(self, request: PolicyRequest) -> PolicyVerdict | None:
        if request.cost_usd > self.config.max_cost_usd:
            return _deny(
                ReasonCode.BUDGET_EXHAUSTED,
                f"declared cost {request.cost_usd:.2f} USD exceeds the per-action cap "
                f"({self.config.max_cost_usd:.2f})",
                rule=request.action,
            )
        if request.tokens > self.config.max_tokens:
            return _deny(
                ReasonCode.BUDGET_EXHAUSTED,
                f"declared {request.tokens} tokens exceed the per-action cap "
                f"({self.config.max_tokens})",
                rule=request.action,
            )
        if request.compute_minutes > self.config.max_compute_minutes:
            return _deny(
                ReasonCode.BUDGET_EXHAUSTED,
                f"declared {request.compute_minutes:.0f} compute minutes exceed the cap "
                f"({self.config.max_compute_minutes:.0f})",
                rule=request.action,
            )
        return None

    def _approval_held(self, request: PolicyRequest, rule: Rule) -> bool:
        reference = (request.approval_id or "").strip()
        if not reference:
            return False
        prefix = rule.approval_prefix or request.action
        approval = reference if ":" in reference else f"{prefix}:{reference}"
        return approval in request.principal.approvals or reference in request.principal.approvals

    # -- audit ------------------------------------------------------------
    def _record(self, record: PolicyRecord) -> None:
        self.audit.record(record)

    def _decision_id(self, request: PolicyRequest) -> str:
        fingerprint = request.fingerprint()
        seed = f"{self.version}:{request.action}:{request.principal.principal_id}:{fingerprint}"
        return f"pd-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"

    # -- operator views ---------------------------------------------------
    def decisions(self, *, limit: int = 50, decision: str | None = None) -> list[dict[str, Any]]:
        items = list(self.audit.records())
        payload = [item.to_dict() for item in items]
        if decision:
            payload = [item for item in payload if item.get("decision") == decision]
        return list(reversed(payload))[: max(0, int(limit))]

    def verify_audit(self) -> dict[str, Any]:
        return dict(self.audit.verify())

    def describe(self) -> dict[str, Any]:
        return {
            "policy_version": self.version,
            "config": self.config.to_dict(),
            "rule_count": len(self.rules),
            "actions": sorted(self.rules),
            "agent_ceiling": Sensitivity.INTERNAL.name.lower(),
            "notes": (
                "decisions are computed from the principal, action, resource and declared "
                "context; no prompt or tool output is an input"
            ),
        }


_DEFAULT_ENGINE: PolicyEngine | None = None


def default_engine() -> PolicyEngine:
    """The process-wide engine, built from settings on first use."""

    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        try:
            from enzyme_x.config import get_settings

            _DEFAULT_ENGINE = PolicyEngine.from_settings(get_settings())
        except Exception:  # pragma: no cover - configuration must not break the guard
            _DEFAULT_ENGINE = PolicyEngine()
    return _DEFAULT_ENGINE


def set_default_engine(engine: PolicyEngine | None) -> None:
    """Install an engine (tests, CLI bootstrap). ``None`` restores lazy construction."""

    global _DEFAULT_ENGINE
    _DEFAULT_ENGINE = engine


__all__ = [
    "POLICY_VERSION",
    "PolicyEngine",
    "default_engine",
    "redact",
    "set_default_engine",
    "Resource",
]
