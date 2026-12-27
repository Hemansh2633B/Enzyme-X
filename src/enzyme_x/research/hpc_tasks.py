"""HPC integration for the research cycle (Sprint 6E/§22–24).

Converts prioritised research-cycle actions into scheduler tasks
through the Sprint 4 execution interface. Workers write immutable
artifacts only; the coordinator (this module's caller) owns DB state.
Budget enforcement happens *before* submission via IterationManager.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.hpc.scheduler import LocalScheduler
from enzyme_x.hpc.tasks import ResourceRequest, TaskSpec
from enzyme_x.research.cycle import prioritise_computation
from enzyme_x.research.iterations import IterationManager


def build_cycle_workload(
    actions: list[dict[str, Any]],
    *,
    workflow_id: str = "enzyme-x-research-cycle",
) -> list[TaskSpec]:
    """Map prioritised actions to command tasks (no callable shipping)."""
    ordered = prioritise_computation(actions)
    specs: list[TaskSpec] = []
    for action in ordered:
        kind = str(action.get("kind"))
        command = action.get("command")
        if not command:
            # Deterministic CLI equivalents for the standard kinds.
            command = _default_command(kind, action)
        resources = ResourceRequest(
            cpus=int(action.get("cpus") or 2),
            mem_mb=int(action.get("mem_mb") or 4096),
            gpus=int(action.get("gpus") or 0),
            walltime_minutes=int(action.get("walltime_minutes") or 120),
        )
        _TASK_TYPE_MAP = {
            "retrospective_benchmark": "benchmark",
            "embedding_generation": "embedding",
            "model_training": "training",
            "structure_prediction": "structure_prediction",
            "structure_retrieval": "structure_retrieval",
            "structural_features": "structural_features",
            "evidence_retrieval": "generic_command",
            "lightweight_inference": "evaluation",
            "model_comparison": "evaluation",
        }
        specs.append(
            TaskSpec(
                task_type=_TASK_TYPE_MAP.get(kind, "generic_command"),
                stage=kind,
                workflow_id=workflow_id,
                config={
                    "priority_rank": action.get("priority_rank"),
                    "estimated_cost_units": action.get("estimated_cost_units"),
                    "justification": action.get("justification"),
                },
                command=[str(c) for c in command],
                resources=resources,
            )
        )
    return specs


def _default_command(kind: str, action: dict[str, Any]) -> list[str]:
    if kind == "retrospective_benchmark":
        target = str(action.get("target_key") or "tpa_release")
        return ["enzyme-x", "active-learning", "benchmark", "--target", target]
    if kind == "embedding_generation":
        return ["enzyme-x", "proteins", "embed", "--help"]
    if kind == "model_training":
        return ["enzyme-x", "prediction", "train", "--help"]
    if kind == "structure_prediction":
        return ["enzyme-x", "structures", "predict", "--help"]
    return ["enzyme-x", "--help"]


def submit_cycle_workload(
    session: Session,
    *,
    session_id: str,
    actions: list[dict[str, Any]],
    jobs_dir: Any,
    tasks_dir: Any,
    wait: bool = True,
) -> dict[str, Any]:
    """Budget-check, prioritise, then submit through the HPC interface."""
    manager = IterationManager(session)
    planned = len(actions)
    check = manager.check_budget(session_id, planned_tasks=planned)
    if not check["allowed"]:
        raise DataValidationError(
            "Resource budget would be exceeded by research workload.",
            {"violations": check["violations"]},
        )
    specs = build_cycle_workload(actions)
    scheduler = LocalScheduler(jobs_dir, tasks_dir)
    submitted = []
    for spec in specs:
        record = scheduler.submit(spec, wait=wait)
        submitted.append(
            {
                "job_id": record.job_id,
                "task_id": record.task_id,
                "task_type": spec.task_type,
                "status": record.status,
                "priority_rank": (spec.config or {}).get("priority_rank"),
            }
        )
    manager.record_consumption(session_id, tasks=len(submitted))
    return {
        "session_id": session_id,
        "budget_check": check,
        "submitted": submitted,
        "note": (
            "Workers produce immutable artifacts; ingestion into the "
            "database remains a coordinator action (no concurrent writes)."
        ),
    }
