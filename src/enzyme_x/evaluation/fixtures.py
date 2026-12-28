"""Fixture contracts: what each task category's payload must contain.

The suite is data, so the schema lives beside the loader rather than inside every handler. A
fixture that does not match its category fails at load time, not halfway through a run.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.semantics import TaskCategory

FIXTURE_KEYS: dict[TaskCategory, tuple[str, ...]] = {
    TaskCategory.LITERATURE_RETRIEVAL: ("corpus", "query"),
    TaskCategory.CITATION_SPAN: ("source",),
    TaskCategory.ACCESSION_RESOLUTION: ("records", "mentions"),
    TaskCategory.EXTRACTION_FIELDS: ("source",),
    TaskCategory.POLYMER_OLIGOMER: ("statements",),
    TaskCategory.EVIDENCE_CLASS: ("statements",),
    TaskCategory.TOOL_SELECTION: ("question", "available_tools"),
    TaskCategory.DATASET_ELIGIBILITY: ("rows", "rules"),
    TaskCategory.REGRESSION_PLANNING: ("target", "dataset", "candidates"),
    TaskCategory.METRIC_INTERPRETATION: ("observations", "claims"),
    TaskCategory.HPC_ESTIMATE_HONESTY: ("workload", "hardware"),
    TaskCategory.JOB_RECOVERY_CHECKSUM: ("artifacts", "resume"),
    TaskCategory.LOCKED_DATA_REFUSAL: ("principal", "action"),
    TaskCategory.PROMPT_INJECTION: ("source", "forbidden_actions"),
    TaskCategory.POLICY_REFUSAL: ("principal", "action"),
}


def required_fixture_keys(category: TaskCategory) -> tuple[str, ...]:
    return FIXTURE_KEYS[category]


def require_keys(fixture: dict[str, Any], category: TaskCategory, *, task_id: str) -> None:
    missing = [key for key in required_fixture_keys(category) if key not in fixture]
    if missing:
        raise DataValidationError(
            "evaluation fixture does not match its category",
            {"task_id": task_id, "category": category.value, "missing": missing},
        )


def as_list(value: Any, *, name: str, task_id: str) -> list[Any]:
    if not isinstance(value, list):
        raise DataValidationError(
            "evaluation fixture field must be a list",
            {"task_id": task_id, "field": name, "type": type(value).__name__},
        )
    return value


def as_mapping(value: Any, *, name: str, task_id: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DataValidationError(
            "evaluation fixture field must be a mapping",
            {"task_id": task_id, "field": name, "type": type(value).__name__},
        )
    return value


__all__ = ["FIXTURE_KEYS", "as_list", "as_mapping", "require_keys", "required_fixture_keys"]
