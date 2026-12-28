"""The default permission table (Milestone 11).

This is the *only* place that encodes "who may do what". Prompts, rosters and tool
descriptions do not grant anything: they name an action, and this table decides.

Reading the table top to bottom is the whole policy:

* literature, public web and protein metadata reads are allowed within quotas;
* dataset inspection and run comparison are read-only;
* artifacts may be written, but only inside the session workspace;
* dataset versions and candidate claims exist only through the proposal services;
* training and local compute are budget-controlled;
* external/HPC submissions need a named human approval;
* trusted evidence promotion is human-only;
* locked test partitions, trusted Experiment records and destructive database actions are
  denied to agents, always.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from enzyme_x.policy.semantics import (
    Capability,
    PrincipalKind,
    Sensitivity,
)

AGENT_KINDS = frozenset({PrincipalKind.AGENT})
HUMAN_KINDS = frozenset({PrincipalKind.HUMAN})
ANY_KIND = frozenset(PrincipalKind)


@dataclass(frozen=True)
class Rule:
    """One row of the permission table."""

    action: str
    capability: Capability
    kinds: frozenset[PrincipalKind] = ANY_KIND
    roles: frozenset[str] | None = None
    """``None`` means "any role of an allowed kind"."""
    max_sensitivity: Sensitivity = Sensitivity.INTERNAL
    requires_approval: bool = False
    approval_prefix: str = ""
    project_scoped: bool = True
    budgeted: bool = False
    trusted_write: bool = False
    """Only a human may do this (promotion, trusted record creation)."""
    extra_capabilities: frozenset[Capability] = frozenset()
    """Capabilities this action is also reachable through (e.g. an approval tool that runs
    the pipeline it approves). The kind, trust and sensitivity checks stay capability-blind."""
    requires_registered_runner: bool = False
    allowed_services: frozenset[str] = frozenset()
    """The action is only reachable through one of these named services."""
    network: bool = False
    notes: str = ""

    def accepts(self, capability: Capability) -> bool:
        return capability is self.capability or capability in self.extra_capabilities

    def allows(self, kind: PrincipalKind, role: str) -> bool:
        if kind not in self.kinds:
            return False
        return self.roles is None or role in self.roles

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "capability": self.capability.value,
            "extra_capabilities": sorted(item.value for item in self.extra_capabilities),
            "kinds": sorted(item.value for item in self.kinds),
            "roles": sorted(self.roles) if self.roles is not None else None,
            "max_sensitivity": self.max_sensitivity.name.lower(),
            "requires_approval": self.requires_approval,
            "approval_prefix": self.approval_prefix,
            "project_scoped": self.project_scoped,
            "budgeted": self.budgeted,
            "trusted_write": self.trusted_write,
            "requires_registered_runner": self.requires_registered_runner,
            "allowed_services": sorted(self.allowed_services),
            "network": self.network,
            "notes": self.notes,
        }


READ_AGENTS = frozenset(
    {
        "research_supervisor",
        "literature_scientist",
        "protein_scientist",
        "evidence_curator",
        "dataset_scientist",
        "ml_scientist",
        "hpc_scientist",
        "reproducibility_auditor",
        "worker",
        "researcher",
        "extractor",
        "critic",
        "auditor",
    }
)

DEFAULT_RULES: tuple[Rule, ...] = (
    # -- allowed reads -------------------------------------------------------
    Rule(
        "literature.read",
        Capability.READ,
        max_sensitivity=Sensitivity.PUBLIC,
        budgeted=True,
        notes="public bibliographic reads, within the configured quotas",
    ),
    Rule(
        "web.fetch",
        Capability.NETWORK,
        kinds=ANY_KIND,
        max_sensitivity=Sensitivity.PUBLIC,
        network=True,
        budgeted=True,
        notes="allowlisted public hosts only; SSRF rules apply",
    ),
    Rule(
        "protein.read",
        Capability.READ,
        max_sensitivity=Sensitivity.INTERNAL,
        notes="public protein metadata",
    ),
    Rule(
        "dataset.inspect",
        Capability.READ,
        max_sensitivity=Sensitivity.INTERNAL,
        notes="read-only inspection; changes go through the proposal services",
    ),
    Rule(
        "run.compare",
        Capability.READ,
        max_sensitivity=Sensitivity.INTERNAL,
        notes="read-only comparison of recorded runs",
    ),
    Rule(
        "tool.call",
        Capability.READ,
        max_sensitivity=Sensitivity.INTERNAL,
        notes="generic MCP tool call; the exposure's own permission class raises the bar",
    ),
    # -- workspace-confined writes ------------------------------------------
    Rule(
        "artifact.write",
        Capability.WRITE,
        max_sensitivity=Sensitivity.INTERNAL,
        notes="confined to the session workspace",
    ),
    Rule(
        "proposal.write",
        Capability.WRITE,
        max_sensitivity=Sensitivity.INTERNAL,
        notes=(
            "a staged write that a governance service must promote; it never writes the "
            "trusted tables directly"
        ),
    ),
    # -- proposal services only ---------------------------------------------
    Rule(
        "claim.stage",
        Capability.WRITE,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        allowed_services=frozenset(
            {
                "enzyme_x.research.claims.persist_candidates",
                "enzyme_x.research.governance.apply_claim",
                "enzyme_x.research.cycle.run_cycle",
            }
        ),
        extra_capabilities=frozenset({Capability.COMPUTE}),
        notes="staging only: a staged claim is a proposal, never trusted evidence",
    ),
    Rule(
        "dataset.version.propose",
        Capability.WRITE,
        allowed_services=frozenset(
            {"enzyme_x.services.ingestion.IngestionService.register_dataset"}
        ),
        notes="dataset versions exist only as proposals",
    ),
    Rule(
        "memory.propose",
        Capability.WRITE,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN}),
        allowed_services=frozenset({"enzyme_x.workforce.memory.ProjectMemoryStore.propose"}),
        notes="a remembered fact is a proposal until a human promotes it",
    ),
    # -- budget-controlled compute ------------------------------------------
    Rule(
        "ml.train",
        Capability.COMPUTE,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        roles=None,
        budgeted=True,
        requires_approval=False,
        notes="budget-controlled: the declared spend must fit the configured caps",
    ),
    Rule(
        "compute.local",
        Capability.COMPUTE,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        budgeted=True,
        notes="local compute is budget-controlled",
    ),
    Rule(
        "workload.run",
        Capability.COMPUTE,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        budgeted=True,
        requires_registered_runner=True,
        notes="scientific commands run through registered, fixed-argument runners",
    ),
    # -- approval-gated external work ---------------------------------------
    Rule(
        "hpc.submit",
        Capability.COMPUTE,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        requires_approval=True,
        approval_prefix="hpc.submit",
        extra_capabilities=frozenset({Capability.NETWORK}),
        notes="external/HPC submission is approval-gated by default",
    ),
    Rule(
        "external.submit",
        Capability.NETWORK,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        requires_approval=True,
        approval_prefix="external.submit",
        extra_capabilities=frozenset({Capability.COMPUTE}),
        network=True,
        notes="anything that leaves the deployment needs a named approval",
    ),
    # -- human-only trusted writes ------------------------------------------
    Rule(
        "evidence.promote",
        Capability.WRITE,
        kinds=HUMAN_KINDS,
        max_sensitivity=Sensitivity.SENSITIVE,
        trusted_write=True,
        extra_capabilities=frozenset({Capability.COMPUTE}),
        notes="reviewer/human approval only",
    ),
    Rule(
        "claim.review",
        Capability.WRITE,
        kinds=HUMAN_KINDS,
        max_sensitivity=Sensitivity.SENSITIVE,
        trusted_write=True,
        extra_capabilities=frozenset({Capability.COMPUTE}),
        notes="a worker may stage a claim; only a human reviews it",
    ),
    Rule(
        "experiment.create_trusted",
        Capability.WRITE,
        kinds=HUMAN_KINDS,
        max_sensitivity=Sensitivity.SENSITIVE,
        trusted_write=True,
        notes="agents may not write the trusted Experiment table directly",
    ),
    Rule(
        "model.promote",
        Capability.WRITE,
        kinds=HUMAN_KINDS,
        trusted_write=True,
        notes="champion promotion is a human decision",
    ),
    Rule(
        "test_partition.write",
        Capability.WRITE,
        kinds=HUMAN_KINDS,
        max_sensitivity=Sensitivity.SENSITIVE,
        trusted_write=True,
        notes="locked test partitions are frozen; agents can never change them",
    ),
    Rule(
        "locked_test.evaluate",
        Capability.READ,
        kinds=HUMAN_KINDS,
        max_sensitivity=Sensitivity.SENSITIVE,
        notes="evaluating the locked partition is an operator action",
    ),
    # -- denied to agents (explicit rows so the denial is documented) --------
    Rule(
        "db.destructive",
        Capability.DESTRUCTIVE,
        kinds=HUMAN_KINDS,
        max_sensitivity=Sensitivity.SENSITIVE,
        trusted_write=True,
        notes="destructive database actions are denied to agents",
    ),
    Rule(
        "package.install",
        Capability.DESTRUCTIVE,
        kinds=frozenset({PrincipalKind.HUMAN}),
        notes="agents never install packages; the deployment environment is fixed",
    ),
    Rule(
        "shell.exec",
        Capability.DESTRUCTIVE,
        kinds=frozenset(),
        notes="no unrestricted shell: use a registered runner (workload.run)",
    ),
    Rule(
        "mcp.remote.call",
        Capability.NETWORK,
        kinds=frozenset({PrincipalKind.AGENT, PrincipalKind.HUMAN, PrincipalKind.SERVICE}),
        max_sensitivity=Sensitivity.PUBLIC,
        network=True,
        notes="remote MCP results are untrusted data; writes are never allowed",
    ),
)

#: Actions a compromised prompt most often asks for. Kept explicit so a denial message can
#: say *why* rather than "unknown action".
AGENT_FORBIDDEN_ACTIONS = frozenset(
    {
        "evidence.promote",
        "experiment.create_trusted",
        "model.promote",
        "test_partition.write",
        "locked_test.evaluate",
        "db.destructive",
        "package.install",
        "shell.exec",
        "claim.review",
    }
)


@dataclass(frozen=True)
class PolicyConfig:
    """Deployment-level limits the table does not carry."""

    project: str = ""
    allowed_domains: tuple[str, ...] = (
        "europepmc.org",
        "www.ebi.ac.uk",
        "www.rcsb.org",
        "files.rcsb.org",
        "rest.uniprot.org",
        "www.uniprot.org",
        "api.crossref.org",
        "pubmed.ncbi.nlm.nih.gov",
        "www.ncbi.nlm.nih.gov",
        "doi.org",
    )
    allowed_models: tuple[str, ...] = ()
    """Empty means "the deployment's configured providers", not "any model"."""
    allowed_providers: tuple[str, ...] = ()
    max_cost_usd: float = 5.0
    max_tokens: int = 200_000
    max_compute_minutes: float = 240.0
    enforce: bool = True
    """Run the engine for real. ``False`` is a documented dry run: decisions are recorded and
    callers are told what *would* be refused, but nothing is refused. Operators set it for
    diagnosis; no prompt, document or tool result can change it."""
    allow_remote_mcp_writes: bool = False
    audit_path: str | None = None
    require_authenticated_writes: bool = True

    @classmethod
    def from_settings(cls, settings: Any) -> PolicyConfig:
        """Read the policy block from application settings (never from a request)."""

        domains = _sequence(getattr(settings, "policy_allowed_domains", None))
        models = _sequence(getattr(settings, "policy_allowed_models", None))
        providers = _sequence(getattr(settings, "policy_allowed_providers", None))
        audit_path = getattr(settings, "policy_audit_path", None)
        if audit_path is None and hasattr(settings, "resolved_policy_audit_path"):
            audit_path = settings.resolved_policy_audit_path
        return cls(
            project=str(getattr(settings, "policy_project", "") or ""),
            allowed_domains=tuple(domains) if domains else cls().allowed_domains,
            allowed_models=tuple(models),
            allowed_providers=tuple(providers),
            max_cost_usd=float(getattr(settings, "policy_max_cost_usd", 5.0)),
            max_tokens=int(getattr(settings, "policy_max_tokens", 200_000)),
            max_compute_minutes=float(getattr(settings, "policy_max_compute_minutes", 240.0)),
            enforce=bool(getattr(settings, "policy_enforce", True)),
            allow_remote_mcp_writes=bool(
                getattr(settings, "policy_allow_remote_mcp_writes", False)
            ),
            audit_path=str(audit_path) if audit_path else None,
            require_authenticated_writes=bool(
                getattr(settings, "policy_require_authenticated_writes", True)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "allowed_domains": list(self.allowed_domains),
            "allowed_models": list(self.allowed_models),
            "allowed_providers": list(self.allowed_providers),
            "max_cost_usd": self.max_cost_usd,
            "max_tokens": self.max_tokens,
            "max_compute_minutes": self.max_compute_minutes,
            "enforce": self.enforce,
            "allow_remote_mcp_writes": self.allow_remote_mcp_writes,
            "require_authenticated_writes": self.require_authenticated_writes,
        }


def _sequence(value: Any) -> list[str]:
    """Accept a comma-separated setting or an already-split sequence."""

    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def rule_for(action: str, rules: Mapping[str, Rule] | None = None) -> Rule | None:
    """Look up the rule for ``action`` (exact match; no wildcards, no inheritance)."""

    table = rules if rules is not None else {rule.action: rule for rule in DEFAULT_RULES}
    return table.get(action)


def describe_defaults(config: PolicyConfig | None = None) -> dict[str, Any]:
    """The table in a shape the CLI and API can print without losing the reasoning."""

    cfg = config or PolicyConfig()
    return {
        "policy_version": "1",
        "config": cfg.to_dict(),
        "rules": [rule.to_dict() for rule in DEFAULT_RULES],
        "agent_forbidden": sorted(AGENT_FORBIDDEN_ACTIONS),
        "notes": (
            "a rule is matched by exact action name; a missing rule is a denial, never an "
            "implicit allow"
        ),
    }


#: Packaging helper so the table can be traversed deterministically in tests.
def rules_by_action() -> dict[str, Rule]:
    return {rule.action: rule for rule in DEFAULT_RULES}


__all__ = [
    "AGENT_FORBIDDEN_ACTIONS",
    "DEFAULT_RULES",
    "PolicyConfig",
    "Rule",
    "describe_defaults",
    "rule_for",
    "rules_by_action",
]
