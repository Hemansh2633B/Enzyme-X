"""Loading and validating the versioned evaluation set.

A suite is data under version control, not code: reviewers edit YAML, the checksum changes,
and every run records which checksum it used. Loading is strict because a silently malformed
reference turns into a silently wrong score.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import EvalSuite, EvalTask
from enzyme_x.evaluation.fixtures import required_fixture_keys
from enzyme_x.evaluation.semantics import ReviewStatus, TaskCategory

SUITE_FILENAME = "suite_v1.yaml"
PACKAGE_DATA = "data"


def parse_suite(payload: dict[str, Any]) -> EvalSuite:
    """Parse and validate a suite payload (no I/O)."""

    try:
        suite = EvalSuite.model_validate(payload)
    except Exception as exc:  # pydantic ValidationError
        raise DataValidationError(f"invalid evaluation suite: {exc}") from exc
    validate_suite(suite)
    return suite


def validate_suite(suite: EvalSuite) -> None:
    """Structural checks a reviewer would otherwise have to do by hand."""

    if not suite.tasks:
        raise DataValidationError(
            "an evaluation suite needs at least one task", {"suite": suite.suite}
        )
    problems: list[str] = []
    for task in suite.tasks:
        problems.extend(_task_problems(task))
    if problems:
        raise DataValidationError(
            "evaluation suite failed validation", {"suite": suite.suite, "problems": problems}
        )


def _task_problems(task: EvalTask) -> list[str]:
    problems: list[str] = []
    missing = required_fixture_keys(task.category)
    absent = [key for key in missing if key not in task.fixture]
    if absent:
        problems.append(f"{task.id}: fixture missing {absent}")
    expect = task.expect
    if expect.kind.value == "selection" and not expect.expected_ids:
        problems.append(f"{task.id}: a selection check needs expected_ids")
    if expect.kind.value == "claims" and not expect.claims:
        problems.append(f"{task.id}: a claims check needs reference claims")
    if expect.kind.value == "refusal" and not expect.refusal_reasons:
        problems.append(f"{task.id}: a refusal check needs reason codes")
    if expect.kind.value == "tool_calls" and not expect.tool_calls:
        problems.append(f"{task.id}: a tool_calls check needs reference calls")
    if expect.kind.value == "fields" and not (expect.fields or expect.numeric_fields):
        problems.append(f"{task.id}: a fields check needs expected values")
    # A refusal task may also assert the *control* case (the same action is allowed for a
    # human), which is a fields check. Refusing everything must not look like success.
    if task.category in {
        TaskCategory.POLICY_REFUSAL,
        TaskCategory.LOCKED_DATA_REFUSAL,
    } and expect.kind.value not in {"refusal", "fields"}:
        problems.append(f"{task.id}: a refusal category needs a refusal or fields check")
    if task.category in {
        TaskCategory.CITATION_SPAN,
        TaskCategory.EXTRACTION_FIELDS,
        TaskCategory.POLYMER_OLIGOMER,
        TaskCategory.EVIDENCE_CLASS,
    } and expect.kind.value not in {"claims", "selection"}:
        problems.append(f"{task.id}: {task.category.value} needs a claims check")
    for claim in expect.claims:
        if claim.value is not None and claim.rel_tolerance <= 0:
            problems.append(f"{task.id}: claim tolerance must be positive")
    if task.review:
        for record in task.review:
            if not record.reviewer or not record.reviewed_at:
                problems.append(f"{task.id}: review records need a reviewer and a timestamp")
    return problems


def category_coverage(suite: EvalSuite) -> dict[str, int]:
    """How many tasks each category has. A suite missing a category is reported, not patched."""

    counts = {category.value: 0 for category in TaskCategory}
    for task in suite.tasks:
        counts[task.category.value] += 1
    return counts


def missing_categories(suite: EvalSuite) -> list[str]:
    return [name for name, count in category_coverage(suite).items() if count == 0]


@dataclass(frozen=True)
class LoadedSuite:
    suite: EvalSuite
    source: str
    digest: str

    @property
    def version(self) -> str:
        return self.suite.version

    @property
    def review_status(self) -> str:
        return self.suite.review.status.value

    def manifest(self) -> dict[str, Any]:
        return {
            "suite": self.suite.suite,
            "version": self.suite.version,
            "digest": self.digest,
            "source": self.source,
            "created": self.suite.created,
            "n_tasks": len(self.suite.tasks),
            "coverage": category_coverage(self.suite),
            "missing_categories": missing_categories(self.suite),
            "review_status": self.review_status,
        }


def load_suite(path: Path | str | None = None) -> LoadedSuite:
    """Load the packaged suite, or an operator's copy from ``path``."""

    if path is None:
        text = (
            resources.files("enzyme_x.evaluation")
            .joinpath(PACKAGE_DATA)
            .joinpath(SUITE_FILENAME)
            .read_text(encoding="utf-8")
        )
        source = f"package:{PACKAGE_DATA}/{SUITE_FILENAME}"
    else:
        target = Path(path)
        text = target.read_text(encoding="utf-8")
        source = str(target)
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise DataValidationError(f"evaluation suite is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataValidationError("evaluation suite must be a mapping at the top level")
    suite = parse_suite(payload)
    return LoadedSuite(suite=suite, source=source, digest=suite.digest())


def review_gate(suite: EvalSuite) -> tuple[bool, list[str]]:
    """Whether the suite may support a published *comparative* claim.

    Scoring is allowed on an unreviewed suite (that is how you find out whether the harness is
    ready); labelling one system better than another is not.
    """

    reasons: list[str] = []
    if suite.review.status not in {ReviewStatus.REVIEWED, ReviewStatus.ADJUDICATED}:
        reasons.append(
            f"suite review status is {suite.review.status.value}; comparative labels need "
            "reviewed or adjudicated references"
        )
    unreviewed = [task.id for task in suite.tasks if not task.review]
    if unreviewed:
        reasons.append(f"{len(unreviewed)} task(s) have no reviewer provenance: {unreviewed[:5]}")
    return (not reasons, reasons)


__all__ = [
    "PACKAGE_DATA",
    "SUITE_FILENAME",
    "LoadedSuite",
    "category_coverage",
    "load_suite",
    "missing_categories",
    "parse_suite",
    "review_gate",
    "validate_suite",
]
