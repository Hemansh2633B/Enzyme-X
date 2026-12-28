"""Milestone 10: the autonomous research workflow on top of EGIR.

EGIR stays the state authority. A *workflow session* is a normal EGIR
``research_sessions`` row whose config carries a ``workflow`` block; every iteration runs
the sixteen workflow stages inside EGIR's existing ``run_iteration`` resumability store and
hands a typed decision back to EGIR. Nothing here creates a second lifecycle, scheduler or
job database.

Modules
-------
``semantics``  the shared vocabulary: stages, stop reasons, approval kinds, refusals.
``contracts``  the strict pydantic payloads (scope, budget, dossier, decision).
``catalog``    the ten reusable workflow definitions.
``budget``     per-iteration budgets for search, tools, tokens, cost, wall time and HPC.
``progress``   progress classification, plateau/duplicate detection and the stop decision.
``stages``     the sixteen stage implementations.
``dossier``    evidence collection, dossier construction, sealing, export and reload.
``runner``     the per-iteration driver that reuses EGIR's step store.
``service``    the operator-facing API/CLI surface (create, run, pause, approve, resume…).
"""

from __future__ import annotations

from enzyme_x.workflow.budget import BudgetRefusedError, BudgetTracker, budget_from_settings
from enzyme_x.workflow.catalog import (
    WorkflowDefinition,
    catalog_view,
    default_workflow,
    definition,
    is_known,
)
from enzyme_x.workflow.catalog import catalog as workflow_catalog
from enzyme_x.workflow.contracts import (
    Dossier,
    DossierExport,
    EvidenceAudit,
    IterationBudget,
    IterationDecision,
    ProgressRecord,
    Scope,
    StopCriteria,
)
from enzyme_x.workflow.dossier import (
    DossierIntegrityError,
    build_dossier,
    dossier_files,
    export_dossier,
    load_dossier,
)
from enzyme_x.workflow.progress import decide
from enzyme_x.workflow.runner import WorkflowIterationRunner, workflow_config
from enzyme_x.workflow.semantics import (
    STAGE_ORDER,
    ApprovalKind,
    IterationVerdict,
    ProtectedConstraintError,
    StopReason,
    WorkflowStage,
    WorkflowType,
)
from enzyme_x.workflow.service import (
    ResearchWorkflowService,
    available_stop_reasons,
    refusal_payload,
)

__all__ = [
    "ApprovalKind",
    "BudgetRefusedError",
    "BudgetTracker",
    "Dossier",
    "DossierExport",
    "DossierIntegrityError",
    "EvidenceAudit",
    "IterationBudget",
    "IterationDecision",
    "IterationVerdict",
    "ProgressRecord",
    "ProtectedConstraintError",
    "ResearchWorkflowService",
    "STAGE_ORDER",
    "Scope",
    "StopCriteria",
    "StopReason",
    "WorkflowDefinition",
    "WorkflowIterationRunner",
    "WorkflowStage",
    "WorkflowType",
    "available_stop_reasons",
    "budget_from_settings",
    "build_dossier",
    "catalog_view",
    "decide",
    "default_workflow",
    "definition",
    "dossier_files",
    "export_dossier",
    "is_known",
    "load_dossier",
    "refusal_payload",
    "workflow_catalog",
    "workflow_config",
]
