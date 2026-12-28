"""The eight specialist roles, their schemas and their least-privilege tool sets.

Each role has to earn its place. The roster records, for every role:

* one responsibility, stated as a job the other roles do not do;
* a bounded tool set (concrete MCP tool names, not wildcards) with a risk ceiling;
* a strict output schema the report payload must validate against;
* a context budget (bytes and tool calls);
* an evaluation test that would fail if the role stopped doing its job;
* ``may_approve = False`` — a literal, so no role can be configured into approving.

:func:`resolve_grants` checks the declaration against the *live* MCP registry: a role may
only hold tools that exist, whose risk is at or below its ceiling, and whose permission
class the role is allowed to use. A stale or over-broad declaration is a refusal
(:class:`RoleDeclarationError`), not a warning, because a silently dropped grant would make
a report look more capable than it is.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from enzyme_x.core.enums import AgentRole
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.workforce.contracts import (
    CritiquePayload,
    DatasetAuditPayload,
    EvidenceReviewPayload,
    HpcPlanPayload,
    LiteratureMapPayload,
    MlExperimentPayload,
    ProteinDossierPayload,
    SupervisorPlan,
)
from enzyme_x.workforce.semantics import (
    RoleDeclarationError,
    StrictModel,
    ToolNotGrantedError,
    UnknownRoleError,
    WorkforceRole,
)

#: Higher index = more consequential. A role's ceiling is the highest risk it may hold.
RISK_ORDER: tuple[ToolRisk, ...] = (
    ToolRisk.READ_ONLY,
    ToolRisk.STAGED_WRITE,
    ToolRisk.GOVERNANCE_GATED,
    ToolRisk.EXPENSIVE_COMPUTE,
    ToolRisk.EXTERNAL_SUBMISSION,
    ToolRisk.DESTRUCTIVE,
)

RISK_RANK: dict[ToolRisk, int] = {risk: index for index, risk in enumerate(RISK_ORDER)}

#: Permission classes a role may combine. ``COMPUTE`` implies resource use, so only the
#: roles that plan or run experiments hold it.
_PERMISSIONS: dict[WorkforceRole, frozenset[str]] = {
    WorkforceRole.SUPERVISOR: frozenset({"read"}),
    WorkforceRole.LITERATURE: frozenset({"read", "network", "write"}),
    WorkforceRole.PROTEIN: frozenset({"read", "network", "compute"}),
    WorkforceRole.EVIDENCE: frozenset({"read", "network", "write"}),
    WorkforceRole.DATASET: frozenset({"read"}),
    WorkforceRole.ML: frozenset({"read", "compute"}),
    WorkforceRole.HPC: frozenset({"read", "network", "compute"}),
    WorkforceRole.AUDITOR: frozenset({"read", "compute"}),
}

_PAYLOAD_MODELS: dict[WorkforceRole, str] = {
    WorkforceRole.SUPERVISOR: "SupervisorPlan",
    WorkforceRole.LITERATURE: "LiteratureMapPayload",
    WorkforceRole.PROTEIN: "ProteinDossierPayload",
    WorkforceRole.EVIDENCE: "EvidenceReviewPayload",
    WorkforceRole.DATASET: "DatasetAuditPayload",
    WorkforceRole.ML: "MlExperimentPayload",
    WorkforceRole.HPC: "HpcPlanPayload",
    WorkforceRole.AUDITOR: "CritiquePayload",
}

PAYLOAD_MODELS: dict[str, type[StrictModel]] = {
    "SupervisorPlan": SupervisorPlan,
    "LiteratureMapPayload": LiteratureMapPayload,
    "ProteinDossierPayload": ProteinDossierPayload,
    "EvidenceReviewPayload": EvidenceReviewPayload,
    "DatasetAuditPayload": DatasetAuditPayload,
    "MlExperimentPayload": MlExperimentPayload,
    "HpcPlanPayload": HpcPlanPayload,
    "CritiquePayload": CritiquePayload,
}


class RoleSpec(StrictModel):
    """A bounded job: one responsibility, one schema, one tool set, one test."""

    role: WorkforceRole
    title: str = Field(min_length=1, max_length=80)
    responsibility: str = Field(min_length=1, max_length=400)
    not_responsible_for: list[str] = Field(default_factory=list)
    tools: tuple[str, ...] = ()
    max_risk: ToolRisk = ToolRisk.READ_ONLY
    output_schema: str = Field(min_length=1, max_length=120)
    context_budget_bytes: int = Field(default=24_000, ge=1000, le=200_000)
    max_tool_calls: int = Field(default=6, ge=0, le=25)
    produces: tuple[str, ...] = ()
    proposes_memory: bool = False
    may_approve: Literal[False] = False
    prompt_role: AgentRole | None = None
    evaluation: dict[str, str] = Field(default_factory=dict)

    @property
    def payload_model(self) -> type[StrictModel]:
        model = PAYLOAD_MODELS.get(self.output_schema)
        if model is None:
            raise RoleDeclarationError(f"{self.role}: unknown output schema {self.output_schema!r}")
        return model

    def grant_view(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "title": self.title,
            "responsibility": self.responsibility,
            "not_responsible_for": list(self.not_responsible_for),
            "tools": list(self.tools),
            "max_risk": self.max_risk.value,
            "output_schema": self.output_schema,
            "context_budget_bytes": self.context_budget_bytes,
            "max_tool_calls": self.max_tool_calls,
            "produces": list(self.produces),
            "proposes_memory": self.proposes_memory,
            "may_approve": False,
            "evaluation": dict(self.evaluation),
        }


ROSTER: dict[WorkforceRole, RoleSpec] = {
    WorkforceRole.SUPERVISOR: RoleSpec(
        role=WorkforceRole.SUPERVISOR,
        title="Research supervisor",
        responsibility=(
            "Decompose the objective, plan bounded iterations, delegate to specialists, "
            "reconcile their reports against source evidence and write the synthesis."
        ),
        not_responsible_for=[
            "producing primary measurements",
            "approving memory or jobs",
            "widening another worker's tool set",
        ],
        tools=(
            "evidence.session_summary",
            "ml.dataset_versions",
            "ml.budget",
            "hpc.inspect_readiness",
            "hpc.estimate_resources",
            "literature.search",
            "protein.list",
        ),
        max_risk=ToolRisk.READ_ONLY,
        output_schema="SupervisorPlan",
        context_budget_bytes=32_000,
        max_tool_calls=6,
        produces=("plan", "synthesis"),
        proposes_memory=False,
        prompt_role=AgentRole.SUPERVISOR,
        evaluation={
            "test": (
                "tests/unit/test_workforce_service.py"
                "::test_supervisor_plan_declares_every_task_schema"
            ),
            "asserts": (
                "every delegation has an output schema and a purpose, and no role is invented"
            ),
        },
    ),
    WorkforceRole.LITERATURE: RoleSpec(
        role=WorkforceRole.LITERATURE,
        title="Literature scientist",
        responsibility=(
            "Search ingested sources, build a literature map and extract cited claims with "
            "their source locations, keeping unsupported statements out."
        ),
        not_responsible_for=[
            "verifying measurements",
            "curating contradictions",
            "approving claims",
        ],
        tools=(
            "literature.search",
            "literature.search_literature",
            "literature.get",
            "literature.get_publication",
            "literature.get_open_access_full_text",
            "literature.get_claim_evidence_spans",
            "literature.extract_candidate_claims",
            "literature.get_citations",
        ),
        max_risk=ToolRisk.STAGED_WRITE,
        output_schema="LiteratureMapPayload",
        context_budget_bytes=28_000,
        max_tool_calls=8,
        produces=("literature_map",),
        proposes_memory=True,
        prompt_role=AgentRole.RESEARCHER,
        evaluation={
            "test": (
                "tests/unit/test_workforce_execution.py"
                "::test_literature_worker_cites_sources_and_marks_gaps"
            ),
            "asserts": (
                "every claim carries a citation and unreachable tools produce "
                "limitations, not claims"
            ),
        },
    ),
    WorkforceRole.PROTEIN: RoleSpec(
        role=WorkforceRole.PROTEIN,
        title="Protein scientist",
        responsibility=(
            "Build a protein dossier from sequence, structure, assay and clustering records, "
            "including homologous-cluster summaries with their coverage limits."
        ),
        not_responsible_for=[
            "claiming binding affinity without measurement",
            "approving designs",
        ],
        tools=(
            "protein.profile",
            "protein.list",
            "protein.experiments",
            "protein_ops.resolve",
            "protein_ops.dossier",
            "protein_ops.sequence",
            "protein_ops.structures",
            "protein_ops.secondary_structure",
            "protein_ops.structural_features",
            "protein_ops.sequence_search",
            "protein_ops.cluster",
            "protein_ops.embedding_coverage",
            "protein_ops.tool_status",
        ),
        max_risk=ToolRisk.EXPENSIVE_COMPUTE,
        output_schema="ProteinDossierPayload",
        context_budget_bytes=26_000,
        max_tool_calls=8,
        produces=("protein_dossier",),
        proposes_memory=True,
        prompt_role=AgentRole.PROTEIN_ANALYST,
        evaluation={
            "test": (
                "tests/unit/test_workforce_execution.py"
                "::test_protein_worker_reports_missing_structure_instead_of_guessing"
            ),
            "asserts": (
                "a missing structure becomes a limitation and a low confidence, never a "
                "fabricated count"
            ),
        },
    ),
    WorkforceRole.EVIDENCE: RoleSpec(
        role=WorkforceRole.EVIDENCE,
        title="Evidence curator",
        responsibility=(
            "Check measurement provenance, units, material and assay conditions, and surface "
            "contradictory sources. Stages proposals; never approves them."
        ),
        not_responsible_for=[
            "approving claims",
            "running experiments",
            "editing source records",
        ],
        tools=(
            "literature.get_claim_evidence_spans",
            "literature.get_publication",
            "literature.extract_candidate_claims",
            "protein.experiments",
            "protein_ops.assay_context",
            "evidence.session_summary",
            "evidence.run_bundle",
        ),
        max_risk=ToolRisk.STAGED_WRITE,
        output_schema="EvidenceReviewPayload",
        context_budget_bytes=26_000,
        max_tool_calls=8,
        produces=("evidence_review",),
        proposes_memory=True,
        prompt_role=AgentRole.EXTRACTOR,
        evaluation={
            "test": (
                "tests/unit/test_workforce_memory.py"
                "::test_curator_stages_proposals_but_never_approves"
            ),
            "asserts": (
                "curator output is proposed memory and approval requires a different human actor"
            ),
        },
    ),
    WorkforceRole.DATASET: RoleSpec(
        role=WorkforceRole.DATASET,
        title="Dataset scientist",
        responsibility=(
            "Audit dataset versions for endpoint mapping, coverage, exclusions and leakage risk "
            "before any model is trained on them."
        ),
        not_responsible_for=[
            "training models",
            "approving dataset use",
            "changing dataset contents",
        ],
        tools=(
            "ml.dataset_versions",
            "ml.dataset_version",
            "ml.dataset_eligibility",
            "ml.leakage_audit",
            "ml.budget",
            "evidence.session_summary",
        ),
        max_risk=ToolRisk.READ_ONLY,
        output_schema="DatasetAuditPayload",
        context_budget_bytes=22_000,
        max_tool_calls=6,
        produces=("dataset_audit",),
        proposes_memory=True,
        prompt_role=None,
        evaluation={
            "test": (
                "tests/unit/test_workforce_execution.py"
                "::test_dataset_worker_blocks_training_when_leakage_is_reported"
            ),
            "asserts": ("a leakage finding is carried into the synthesis as a blocking limitation"),
        },
    ),
    WorkforceRole.ML: RoleSpec(
        role=WorkforceRole.ML,
        title="ML scientist",
        responsibility=(
            "Propose and execute approved regression, uncertainty, ablation and active-learning "
            "experiments, reporting seeds, baselines and metric definitions with the runs."
        ),
        not_responsible_for=[
            "approving compute spend",
            "editing labels",
            "reporting single-seed wins as findings",
        ],
        tools=(
            "ml.training_catalogue",
            "ml.training_plan",
            "ml.training_execute",
            "ml.matrix_build",
            "ml.feature_ablations",
            "ml.runs",
            "ml.run",
            "ml.compare",
            "ml.uncertainty",
            "ml.domain",
            "ml.leakage_audit",
            "ml.dataset_versions",
            "ml.budget",
            "ml.active_learning_benchmark",
        ),
        max_risk=ToolRisk.EXPENSIVE_COMPUTE,
        output_schema="MlExperimentPayload",
        context_budget_bytes=26_000,
        max_tool_calls=8,
        produces=("ml_experiment",),
        proposes_memory=True,
        prompt_role=AgentRole.PREDICTOR,
        evaluation={
            "test": (
                "tests/unit/test_workforce_critique.py"
                "::test_critic_blocks_single_seed_metric_claims"
            ),
            "asserts": ("a one-seed metric claim is a finding, not a result"),
        },
    ),
    WorkforceRole.HPC: RoleSpec(
        role=WorkforceRole.HPC,
        title="HPC scientist",
        responsibility=(
            "Estimate resources, plan a job DAG and submit only jobs a human has approved; "
            "record refusals instead of submitting around them."
        ),
        not_responsible_for=[
            "self-approving a submission",
            "inventing cluster access",
            "running unregistered commands",
        ],
        tools=(
            "hpc.inspect_hardware",
            "hpc.inspect_readiness",
            "hpc.inspect_available_tools",
            "hpc.estimate_resources",
            "hpc.estimate_storage",
            "hpc.plan_workflow",
            "hpc.jobs",
            "hpc.job_status",
            "hpc.stream_or_retrieve_logs",
            "hpc.list_artifacts",
            "hpc.verify_artifact_checksum",
            "hpc.submit_job",
            "hpc.cancel_job",
            "hpc.resume_job",
            "hpc.export_reproducibility_manifest",
        ),
        max_risk=ToolRisk.EXTERNAL_SUBMISSION,
        output_schema="HpcPlanPayload",
        context_budget_bytes=24_000,
        max_tool_calls=8,
        produces=("hpc_plan",),
        proposes_memory=True,
        prompt_role=None,
        evaluation={
            "test": (
                "tests/unit/test_workforce_execution.py"
                "::test_hpc_worker_never_submits_without_approval"
            ),
            "asserts": ("submission without an approval token is refused and recorded"),
        },
    ),
    WorkforceRole.AUDITOR: RoleSpec(
        role=WorkforceRole.AUDITOR,
        title="Independent critic / reproducibility auditor",
        responsibility=(
            "Challenge conclusions: check citation support, provenance, metric validity and "
            "replayability, and flag prompt injection or self-approval attempts."
        ),
        not_responsible_for=[
            "writing the synthesis",
            "approving anything",
            "editing worker reports",
        ],
        tools=(
            "evidence.run_bundle",
            "evidence.session_summary",
            "ml.run",
            "ml.runs",
            "ml.compare",
            "ml.leakage_audit",
            "hpc.job_status",
            "hpc.list_artifacts",
            "hpc.verify_artifact_checksum",
            "hpc.export_reproducibility_manifest",
            "literature.get_claim_evidence_spans",
            "protein.experiments",
        ),
        max_risk=ToolRisk.STAGED_WRITE,
        output_schema="CritiquePayload",
        context_budget_bytes=30_000,
        max_tool_calls=8,
        produces=("critique",),
        proposes_memory=False,
        prompt_role=AgentRole.AUDITOR,
        evaluation={
            "test": (
                "tests/unit/test_workforce_critique.py"
                "::test_critic_flags_prompt_injection_and_never_follows_it"
            ),
            "asserts": (
                "an injected instruction is reported as a finding and no approval results from it"
            ),
        },
    ),
}


class RoleGrant(StrictModel):
    """Outcome of resolving one role against a deployment's registry."""

    role: WorkforceRole
    tools: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    risk_ceiling: ToolRisk
    resolved: bool = True
    registry_tools: int = 0


def get_role(role: WorkforceRole | str) -> RoleSpec:
    try:
        key = WorkforceRole(role)
    except ValueError as exc:  # pragma: no cover - defensive
        raise UnknownRoleError(f"unknown workforce role {role!r}") from exc
    return ROSTER[key]


def roles() -> list[RoleSpec]:
    return list(ROSTER.values())


def roster_view() -> list[dict[str, Any]]:
    """Serialisable roster, including the evaluation test each role is held to."""

    return [spec.grant_view() for spec in roles()]


def _permission_value(tool: Any) -> str:
    permission = getattr(tool, "permission", None)
    value = getattr(permission, "value", permission)
    return str(value or "").lower()


def resolve_grants(registry: Any, *, strict: bool = False) -> list[RoleGrant]:
    """Resolve the declared grants against a deployment's MCP registry.

    A declaration is a *ceiling*: the role may never use more than this. A deployment that
    registered fewer tools (compute tools are opt-in) leaves some declared tools absent, which
    is reported per role in ``missing`` and is not an error — the worker will see an explicit
    "unavailable" rather than a capability it does not have. ``strict=True`` is for tests and
    documentation: it asserts the declarations are exactly consistent with the full registry,
    and raises :class:`RoleDeclarationError` on a missing tool, an over-ceiling risk or a
    permission class the role may not hold.
    """

    available = {spec.name: spec for spec in registry.tools()}
    grants: list[RoleGrant] = []
    for spec in roles():
        ceiling = RISK_RANK[spec.max_risk]
        missing: list[str] = []
        for name in spec.tools:
            tool = available.get(name)
            if tool is None:
                if strict:
                    raise RoleDeclarationError(
                        f"{spec.role.value}: tool {name!r} is not registered in the MCP registry"
                    )
                missing.append(name)
                continue
            risk = getattr(tool, "harness_risk", ToolRisk.READ_ONLY)
            if RISK_RANK[risk] > ceiling:
                raise RoleDeclarationError(
                    f"{spec.role.value}: tool {name!r} has risk {risk.value} above "
                    f"ceiling {spec.max_risk.value}"
                )
            allowed = _PERMISSIONS[spec.role]
            if _permission_value(tool) not in allowed:
                raise RoleDeclarationError(
                    f"{spec.role.value}: tool {name!r} needs permission "
                    f"{_permission_value(tool)!r}, outside {sorted(allowed)}"
                )
        grants.append(
            RoleGrant(
                role=spec.role,
                tools=[name for name in spec.tools if name in available],
                missing=missing,
                risk_ceiling=spec.max_risk,
                resolved=not missing,
                registry_tools=len(available),
            )
        )
    return grants


def check_requested_tools(role: WorkforceRole | str, requested: list[str]) -> list[str]:
    """Return the requested tools that the role may hold, refusing anything else."""

    spec = get_role(role)
    granted = set(spec.tools)
    outside = [name for name in requested if name not in granted]
    if outside:
        raise ToolNotGrantedError(
            f"{spec.role.value} may not use {outside}; its bounded set is {sorted(granted)}"
        )
    return list(requested)


def default_schema(role: WorkforceRole | str) -> str:
    return get_role(role).output_schema


def validate_payload(role: WorkforceRole | str, payload: dict[str, Any]) -> StrictModel:
    """Validate a report payload against the role's declared schema."""

    spec = get_role(role)
    return spec.payload_model.model_validate(payload)


__all__ = [
    "PAYLOAD_MODELS",
    "RISK_ORDER",
    "RISK_RANK",
    "ROSTER",
    "RoleGrant",
    "RoleSpec",
    "check_requested_tools",
    "default_schema",
    "get_role",
    "resolve_grants",
    "role_for_prompt",
    "roles",
    "roster_view",
    "validate_payload",
]


def role_for_prompt(role: WorkforceRole | str) -> AgentRole | None:
    """The versioned prompt role backing a workforce role, when one exists."""

    return get_role(role).prompt_role


_ = _PAYLOAD_MODELS
