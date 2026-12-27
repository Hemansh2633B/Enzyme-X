"""Deterministic planner: turn EGIR state into a bounded tool plan.

The planner never invents scientific work. It inspects the authoritative EGIR
session (open gaps, pending claims, known queries) and emits a fixed sequence
of tool steps with stable keys, so plans are reproducible and diffable.
Optional LLM planners may propose steps, but every step is still validated
against the registry and the policy gate before execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy.orm import Session

from enzyme_x.core.enums import CandidateClaimStatus
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.harness.contracts import HarnessPlan, HarnessRunOptions, HarnessStepSpec


@dataclass
class PlannerContext:
    db: Session
    session_id: str
    objective: str
    options: HarnessRunOptions
    iteration_id: str | None = None


@runtime_checkable
class Planner(Protocol):
    name: str
    version: str

    def plan(self, ctx: PlannerContext) -> HarnessPlan: ...


@dataclass(frozen=True)
class _Observed:
    open_gaps: int
    pending_claims: int
    queries: tuple[str, ...]


def observe(ctx: PlannerContext) -> _Observed:
    """Read (never mutate) the EGIR state that shapes the plan."""
    repo = ResearchRepository(ctx.db)
    gaps = [
        gap
        for gap in repo.gaps_for(ctx.session_id, limit=100)
        if gap.status not in {"resolved", "archived"}
    ]
    claims = [
        claim
        for claim in repo.claims_for(ctx.session_id, limit=200)
        if claim.status
        in {
            CandidateClaimStatus.DISCOVERED.value,
            CandidateClaimStatus.PENDING_VERIFICATION.value,
        }
    ]
    queries: list[str] = []
    for question in repo.questions_for(ctx.session_id, limit=25):
        if question.status == "planned":
            for query in (question.search_queries or [])[:2]:
                if query and query not in queries:
                    queries.append(str(query))
    return _Observed(open_gaps=len(gaps), pending_claims=len(claims), queries=tuple(queries))


class DeterministicPlanner:
    """Fixed evidence-audit plan derived from EGIR state."""

    name = "egir-evidence-audit"
    version = "1.0.0"

    def plan(self, ctx: PlannerContext) -> HarnessPlan:
        observed = observe(ctx)
        steps: list[HarnessStepSpec] = [
            HarnessStepSpec(
                step_key="session_overview",
                tool="research.session_overview",
                purpose="Read the authoritative EGIR session state before acting.",
            ),
            HarnessStepSpec(
                step_key="knowledge_indicators",
                tool="research.knowledge_indicators",
                purpose="Record evidence/dataset/predictive indicators for the run.",
                required=False,
            ),
            HarnessStepSpec(
                step_key="detect_gaps",
                tool="research.detect_gaps",
                purpose="Re-run deterministic gap rules so planning is current.",
            ),
        ]
        # detect_gaps runs first in this plan, so question planning is always
        # attempted; the tool itself returns zero questions when no gaps exist.
        steps.append(
            HarnessStepSpec(
                step_key="plan_questions",
                tool="research.plan_questions",
                purpose="Convert the top open gaps into planned questions.",
                arguments={"max_questions": ctx.options.max_questions},
                required=False,
            )
        )
        steps.append(
            HarnessStepSpec(
                step_key="list_pending_claims",
                tool="research.list_pending_claims",
                purpose="Inventory staged claims awaiting verification.",
                arguments={"limit": max(ctx.options.max_claims_to_verify * 2, 10)},
                required=False,
            )
        )
        if observed.pending_claims > 0:
            steps.append(
                HarnessStepSpec(
                    step_key="verify_pending_claims",
                    tool="research.verify_pending_claims",
                    purpose="Deterministically verify and audit pending claims.",
                    arguments={"limit": ctx.options.max_claims_to_verify},
                )
            )
        if ctx.options.include_literature and observed.queries:
            for index, query in enumerate(observed.queries[:2], start=1):
                steps.append(
                    HarnessStepSpec(
                        step_key=f"literature_search_{index}",
                        tool="research.search_literature",
                        purpose=f"Bounded metadata search for planned query: {query[:80]}",
                        arguments={
                            "query": query,
                            "limit": ctx.options.max_publications,
                        },
                        required=False,
                    )
                )
        if ctx.options.include_model_status:
            steps.append(
                HarnessStepSpec(
                    step_key="model_status",
                    tool="prediction.model_status",
                    purpose="Record current model registry/champion state (read-only).",
                    arguments={"limit": 10},
                    required=False,
                )
            )
        rationale = (
            f"Observed {observed.open_gaps} open gap(s) and "
            f"{observed.pending_claims} pending claim(s); planned "
            f"{len(steps)} step(s). Literature retrieval "
            f"{'enabled' if ctx.options.include_literature else 'disabled'}."
        )
        return HarnessPlan(
            planner=self.name,
            planner_version=self.version,
            rationale=rationale,
            steps=steps,
            derived_from={
                "open_gaps": observed.open_gaps,
                "pending_claims": observed.pending_claims,
                "planned_queries": list(observed.queries[:2]),
                "options": ctx.options.model_dump(mode="json"),
            },
            created_at=datetime.now(UTC),
        )


def plan_is_valid(plan: HarnessPlan, registry: Any) -> tuple[bool, list[str]]:
    """Validate a candidate plan against the registry and policy allow-list."""
    problems: list[str] = []
    seen: set[str] = set()
    for step in plan.steps:
        if step.step_key in seen:
            problems.append(f"duplicate step_key {step.step_key!r}")
        seen.add(step.step_key)
        if not registry.has(step.tool):
            problems.append(f"step {step.step_key!r} uses unknown tool {step.tool!r}")
    return (not problems), problems
