"""Scientific-ML MCP server: dataset provenance, audits, planning, approved training.

The server follows the same tiering as the protein server:

``read`` (default tier)
    Dataset versions and eligibility, the training catalogue, recorded runs, leakage
    audits, uncertainty and domain audits, experiment comparison, the experiment
    planner, the research-loop checklist, and acquisition history.
``compute`` (needs ``mcp_enable_compute_tools`` or write tools)
    Matrix construction, feature ablations, a training *plan*, training *execution*,
    locked-test protocol freezing, replay, report export, the retrospective
    active-learning benchmark and measurement prioritisation.

Training is deliberately in the compute tier: it is expensive and it writes run
records. It still cannot touch a target definition, an eligibility threshold or the
locked test — those refusals live in the operation layer, not in the prompt.

Every tool returns the operation envelope: structured result, checksummed artefacts,
parameters, warnings, limitations, provenance and claim class.
"""

from __future__ import annotations

from collections.abc import Callable

from enzyme_x.core.enums import EvidenceType
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.registry import McpRegistry
from enzyme_x.mcp.schemas import (
    AGENT_ROLES,
    DataClassification,
    McpPromptSpec,
    McpResourceSpec,
    McpToolSpec,
    PermissionClass,
    PromptArgument,
    ProvenanceLevel,
    ResourceIntensity,
    ServerDescriptor,
)
from enzyme_x.mcp.servers.outputs import DatasetVersionsOutput, OperationOutput
from enzyme_x.mcp.services import TargetArgs
from enzyme_x.mcp.services_ml_ops import (
    MlAblationArgs,
    MlBenchmarkArgs,
    MlChampionArgs,
    MlCompareArgs,
    MlDomainArgs,
    MlEmptyArgs,
    MlExportArgs,
    MlFreezeArgs,
    MlHistoryArgs,
    MlLeakageArgs,
    MlLoopArgs,
    MlMatrixArgs,
    MlPlanArgs,
    MlPrioritiseArgs,
    MlReplayArgs,
    MlRunArgs,
    MlRunsArgs,
    MlStrategyCompareArgs,
    MlTargetArgs,
    MlTrainingExecuteArgs,
    MlTrainingPlanArgs,
    MlVersionArgs,
)

SERVER = ServerDescriptor(
    name="ml",
    title="Enzyme-X scientific ML",
    description=(
        "Dataset provenance, leakage and calibration audits, a constrained experiment planner, "
        "approved training runs, replay, and retrospective active-learning evaluation — each "
        "result labelled with its data provenance and limitations."
    ),
    instructions=(
        "Start from the dataset version and its eligibility audit, then the leakage audit, then "
        "the planner. Training runs only through ml.training_execute with an approved "
        "configuration; a selection needs several seeds, several metrics and a baseline. Never "
        "treat a predicted value as a measurement, and never quote a metric from a run whose "
        "leakage audit failed."
    ),
    limitations=(
        "no target definition, eligibility threshold or locked-test switch can be set by a tool",
        "observation-level rows are not exposed through this server",
        "training executes CPU-only through the prediction service; no raw database writes",
        "retrospective active-learning results are simulations over known labels",
    ),
)

_SHORT = 30.0
_MEDIUM = 120.0
_LONG = 600.0
_TRAINING = 1800.0


def _read_tools() -> tuple[Callable[[], McpToolSpec], ...]:
    return (
        lambda: McpToolSpec(
            name="ml.budget",
            description="The configured ML budget and whether locked-test evaluation is enabled.",
            server="ml",
            input_model=MlEmptyArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_budget",
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
            limitations=("budgets are deployment configuration; a tool cannot raise them",),
        ),
        lambda: McpToolSpec(
            name="ml.dataset_versions",
            description="List versioned prediction datasets and imported datasets.",
            server="ml",
            input_model=TargetArgs,
            output_model=DatasetVersionsOutput,
            service="enzyme_x.mcp.services.dataset_versions",
            data_classification=DataClassification.INTERNAL,
            provenance=ProvenanceLevel.FULL,
            allowed_roles=frozenset(AGENT_ROLES),
            limitations=("identifiers and checksums only; no observation rows",),
        ),
        lambda: McpToolSpec(
            name="ml.dataset_eligibility",
            description=(
                "Read-only eligibility audit: mapped experiments, exclusion reasons, frozen "
                "thresholds and the latest dataset version."
            ),
            server="ml",
            input_model=MlTargetArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_dataset_eligibility",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.CURATED,
            limitations=(
                "reports eligibility under the frozen configuration; it cannot change it",
                "reads stored records only; nothing is imported or rebuilt",
            ),
        ),
        lambda: McpToolSpec(
            name="ml.dataset_version",
            description="One dataset version with checksums, exclusions, clusters and provenance.",
            server="ml",
            input_model=MlVersionArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_dataset_version",
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.CURATED,
        ),
        lambda: McpToolSpec(
            name="ml.training_catalogue",
            description=(
                "Registered models with availability, feature configurations, split strategies, "
                "targets and the effective budget."
            ),
            server="ml",
            input_model=MlVersionArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_training_catalogue",
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
            limitations=("lists what is registered, not what is scientifically adequate",),
        ),
        lambda: McpToolSpec(
            name="ml.runs",
            description="Recorded training runs with seeds, statuses and provenance labels.",
            server="ml",
            input_model=MlRunsArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_runs",
            timeout_seconds=_SHORT,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
        ),
        lambda: McpToolSpec(
            name="ml.run",
            description=(
                "One run's configuration, seeds, fold metrics, split summary, artefact checksum "
                "and experiment manifest."
            ),
            server="ml",
            input_model=MlRunArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_run",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("one run at one seed is not a model comparison",),
        ),
        lambda: McpToolSpec(
            name="ml.leakage_audit",
            description=(
                "Grouped split plus leakage audit: verdict, findings, group counts and whether the "
                "design is usable for selection."
            ),
            server="ml",
            input_model=MlLeakageArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_leakage_audit",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.CURATED,
            limitations=("a clean verdict is not proof of generalization",),
        ),
        lambda: McpToolSpec(
            name="ml.uncertainty",
            description=(
                "Interval coverage and calibration read from a run's stored OOF predictions."
            ),
            server="ml",
            input_model=MlRunArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_uncertainty",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("coverage on calibration residuals is descriptive, not a guarantee",),
        ),
        lambda: McpToolSpec(
            name="ml.domain",
            description=(
                "Build the applicability-domain reference for a dataset version and assess "
                "candidate feature dicts against it."
            ),
            server="ml",
            input_model=MlDomainArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_domain",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
        ),
        lambda: McpToolSpec(
            name="ml.compare",
            description=(
                "Compare two runs: protocol equivalence, per-metric deltas and whether a "
                "selection claim is allowed on the supplied seeds/metrics/baseline."
            ),
            server="ml",
            input_model=MlCompareArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_compare",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("a champion claim needs several seeds, several metrics and a baseline",),
        ),
        lambda: McpToolSpec(
            name="ml.planner",
            description=(
                "Propose a bounded, Pareto-filtered experiment set for a target: information gain, "
                "expected cost, feasibility and residual uncertainty per proposal."
            ),
            server="ml",
            input_model=MlPlanArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_planner",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
            limitations=(
                "proposals are suggestions; nothing is trained or scheduled",
                "information gain is a coverage-based proxy",
            ),
        ),
        lambda: McpToolSpec(
            name="ml.research_loop",
            description=(
                "Checklist status for the 12-step research loop, with the evidence that satisfies "
                "each step and the gaps that block it."
            ),
            server="ml",
            input_model=MlLoopArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_research_loop",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
        ),
        lambda: McpToolSpec(
            name="ml.champion",
            description="The currently promoted model for a target, with its provenance.",
            server="ml",
            input_model=MlChampionArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_champion",
            timeout_seconds=_SHORT,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
        ),
        lambda: McpToolSpec(
            name="ml.strategy_compare",
            description=(
                "Compare retrospectively simulated acquisition strategies with dispersion and "
                "seed counts."
            ),
            server="ml",
            input_model=MlStrategyCompareArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_strategy_compare",
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("a simulation over known labels is not a prospective hit rate",),
        ),
        lambda: McpToolSpec(
            name="ml.acquisition_history",
            description="Recorded acquisition runs and their pool/result checksums.",
            server="ml",
            input_model=MlHistoryArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_acquisition_history",
            timeout_seconds=_SHORT,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
        ),
    )


def _compute_tools() -> tuple[Callable[[], McpToolSpec], ...]:
    return (
        lambda: McpToolSpec(
            name="ml.matrix_build",
            description=(
                "Assemble the modelling matrix for a dataset version: shape, blocks, column map "
                "and missingness (no rows are returned)."
            ),
            server="ml",
            input_model=MlMatrixArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_matrix_build",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
        ),
        lambda: McpToolSpec(
            name="ml.feature_ablations",
            description=(
                "Plan a representation ablation over registered feature configurations, listing "
                "which blocks the dataset cannot support."
            ),
            server="ml",
            input_model=MlAblationArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_feature_ablations",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.READ_ONLY,
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
            limitations=("a plan only: nothing is trained, absent blocks are never zero-filled",),
        ),
        lambda: McpToolSpec(
            name="ml.training_plan",
            description=(
                "Validate an approved training configuration against the dataset, model registry "
                "and budget; returns the cost estimate and whether approval is required."
            ),
            server="ml",
            input_model=MlTrainingPlanArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_training_plan",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.READ_ONLY,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
            limitations=("planning executes nothing and creates no dataset version",),
        ),
        lambda: McpToolSpec(
            name="ml.training_execute",
            description=(
                "Execute an approved configuration through the prediction service: seed sweep, "
                "grouped CV, optional frozen-protocol locked test, persisted run records and a "
                "checksummed report."
            ),
            server="ml",
            input_model=MlTrainingExecuteArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_training_execute",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_TRAINING,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=(
                "writes run records through the prediction service; no raw database writes",
                "cannot change a target definition, threshold or the locked-test switch",
                "above the approval threshold an approval record is required",
            ),
        ),
        lambda: McpToolSpec(
            name="ml.locked_test_freeze",
            description=(
                "Freeze a checksummed locked-test protocol for one dataset version, models and "
                "seed. Using it additionally needs the operator switch."
            ),
            server="ml",
            input_model=MlFreezeArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_locked_test_freeze",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.READ_ONLY,
            timeout_seconds=_SHORT,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.UNKNOWN,
            limitations=("freezing is a commitment; any change produces a new protocol id",),
        ),
        lambda: McpToolSpec(
            name="ml.experiment_replay",
            description=(
                "Re-execute a recorded run exactly and report whether its metrics reproduced."
            ),
            server="ml",
            input_model=MlReplayArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_experiment_replay",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_TRAINING,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("replay is refused when the dataset checksum changed",),
        ),
        lambda: McpToolSpec(
            name="ml.report_export",
            description=(
                "Export a checksummed report (and reproducibility bundles) for a set of runs, "
                "stating provenance and limitations."
            ),
            server="ml",
            input_model=MlExportArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_report_export",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.READ_ONLY,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
        ),
        lambda: McpToolSpec(
            name="ml.active_learning_benchmark",
            description=(
                "Run and persist a retrospective acquisition benchmark with hidden-label "
                "isolation and a persisted selection log."
            ),
            server="ml",
            input_model=MlBenchmarkArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_active_learning_benchmark",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.HEAVY,
            timeout_seconds=_LONG,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("a simulation over known labels is not prospective evidence",),
        ),
        lambda: McpToolSpec(
            name="ml.prioritise",
            description=(
                "Propose the next measurements to make, with a persisted selection log. Writes no "
                "experiments and changes no labels."
            ),
            server="ml",
            input_model=MlPrioritiseArgs,
            output_model=OperationOutput,
            service="enzyme_x.mcp.services_ml_ops.ml_prioritise",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            intensity=ResourceIntensity.MODERATE,
            timeout_seconds=_MEDIUM,
            allowed_roles=frozenset(AGENT_ROLES),
            evidence_class=EvidenceType.COMPUTATIONAL,
            limitations=("a ranked proposal is not a measurement",),
        ),
    )


def register(registry: McpRegistry) -> None:
    registry.register_server(SERVER)
    for build in _read_tools():
        registry.register_tool(build())
    compute_allowed = registry.options.include_compute_tools or registry.options.include_write_tools
    if compute_allowed:
        for build in _compute_tools():
            registry.register_tool(build())
    registry.register_resource(
        McpResourceSpec(
            uri_template="enzyme-x://dataset-version/{dataset_id}",
            name="dataset-version",
            description="One prediction dataset version, projected onto visible fields.",
            server="ml",
            service="enzyme_x.mcp.services.resource_dataset_version",
            data_classification=DataClassification.INTERNAL,
            visible_fields=(
                "id",
                "target_key",
                "version",
                "status",
                "observation_count",
                "created_at",
            ),
        )
    )
    registry.register_prompt(
        McpPromptSpec(
            name="model_critique",
            description="Critique a training run or registered model against its own evidence.",
            server="ml",
            template="enzyme_x.mcp.prompts.model_critique",
            arguments=(PromptArgument("run_id", "Training run id, run key or model key."),),
        )
    )
    registry.register_prompt(
        McpPromptSpec(
            name="experiment_plan_review",
            description=(
                "Review a proposed experiment set against the budget, leakage status and the "
                "falsifiable question it is meant to answer."
            ),
            server="ml",
            template="enzyme_x.mcp.prompts.experiment_plan_review",
            arguments=(
                PromptArgument("target_key", "Prediction target key, e.g. tpa_release."),
                PromptArgument("hypothesis", "The falsifiable question under test."),
            ),
        )
    )
