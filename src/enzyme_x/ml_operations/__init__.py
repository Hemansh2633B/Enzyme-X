"""Agent-controlled scientific ML operations (Milestone 7).

Thin, typed operations over the existing Phase 3 prediction services plus the active
learning layer. The layer adds no science: it adds an approved configuration, a budget
and approval gate, seed sweeps, a frozen locked-test protocol, leakage and calibration
audits, a Pareto-aware planner, provenance labels and a research-loop checklist.

Public entry point: :class:`enzyme_x.ml_operations.service.MlOperationsService`.
"""

from enzyme_x.ml_operations.budget import MlBudget
from enzyme_x.ml_operations.semantics import (
    GUARDRAILS,
    ApprovalRequired,
    BudgetExceeded,
    DataProvenance,
    EligibilityGuardError,
    LockedTestDenied,
    LockedTestProtocol,
    MlError,
    SelectionBasis,
    SelectionPolicyError,
    build_locked_test_protocol,
    protocol_checksum,
)
from enzyme_x.ml_operations.service import Approval, ApprovedTrainingConfig, MlOperationsService
from enzyme_x.ml_operations.workflow import RESEARCH_LOOP, research_loop_status

__all__ = [
    "GUARDRAILS",
    "RESEARCH_LOOP",
    "Approval",
    "ApprovalRequired",
    "ApprovedTrainingConfig",
    "BudgetExceeded",
    "DataProvenance",
    "EligibilityGuardError",
    "LockedTestDenied",
    "LockedTestProtocol",
    "MlBudget",
    "MlError",
    "MlOperationsService",
    "SelectionBasis",
    "SelectionPolicyError",
    "build_locked_test_protocol",
    "protocol_checksum",
    "research_loop_status",
]
