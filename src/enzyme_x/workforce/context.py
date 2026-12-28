"""Isolated, budgeted context windows for one worker task.

Every worker gets its own window: the task, a curated slice of project memory, the
evidence ids the supervisor is willing to let it use, the tail of the run transcript and a
tool-call budget. Windows are *built*, not inherited, so one worker's reasoning cannot leak
into another's; and they are *bounded*, so a long run cannot silently push the sources a
claim rests on out of the prompt.

When the budget cannot hold the required evidence and caveats, the builder refuses with
:class:`InsufficientContextError`. Truncating away the caveat that made a number
conditional would be worse than not answering.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.workforce.contracts import WorkerBrief
from enzyme_x.workforce.memory import MemoryKeys, ProjectMemoryStore, RunContextStore
from enzyme_x.workforce.roster import get_role
from enzyme_x.workforce.semantics import (
    InsufficientContextError,
    MemoryStatus,
    StrictModel,
    WorkforceRole,
)

_TRUNCATION_MARKER = "\n… <transcript truncated to fit the context budget>"


class MemoryExcerpt(StrictModel):
    """One remembered fact as a worker sees it, including its trust status."""

    record_id: str
    statement: str
    status: str
    evidence_ids: list[str] = []
    confidence: float = 0.0
    stale: bool = False
    valid_until: str | None = None


class WorkerContext(StrictModel):
    """Everything one worker is allowed to see, and how much of the budget it used."""

    task_id: str
    role: WorkforceRole
    objective: str
    question: str
    output_schema: str
    memory: list[MemoryExcerpt] = []
    evidence_ids: list[str] = []
    required_evidence: list[str] = []
    transcript: str = ""
    caveats: list[str] = []
    tool_budget: int = 0
    budget_bytes: int = 0
    bytes_used: int = 0
    summarised: bool = False
    dropped_memory: int = 0
    dropped_evidence: list[str] = []
    limitations: list[str] = []

    def prompt_payload(self) -> dict[str, Any]:
        """The JSON payload handed to a model-backed executor (ids, never prose beyond text)."""

        return {
            "task_id": self.task_id,
            "role": self.role.value,
            "objective": self.objective,
            "question": self.question,
            "output_schema": self.output_schema,
            "memory": [item.model_dump(mode="json") for item in self.memory],
            "evidence_ids": list(self.evidence_ids),
            "required_evidence": list(self.required_evidence),
            "transcript": self.transcript,
            "caveats": list(self.caveats),
            "tool_budget": self.tool_budget,
            "limitations": list(self.limitations),
        }

    def render(self) -> str:
        lines = [
            f"role: {self.role.value}",
            f"objective: {self.objective}",
            f"question: {self.question}",
            f"output_schema: {self.output_schema}",
        ]
        if self.memory:
            lines.append("memory:")
            lines.extend(
                f"- [{item.status}] {item.record_id}: {item.statement} "
                f"(evidence {', '.join(item.evidence_ids) or 'none'})"
                for item in self.memory
            )
        if self.evidence_ids:
            lines.append(f"evidence: {', '.join(self.evidence_ids)}")
        if self.caveats:
            lines.append("caveats:")
            lines.extend(f"- {caveat}" for caveat in self.caveats)
        if self.transcript:
            lines.append("transcript:")
            lines.append(self.transcript)
        return "\n".join(lines)


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _excerpt(record: Any) -> MemoryExcerpt:
    return MemoryExcerpt(
        record_id=record.record_id,
        statement=record.statement,
        status=record.status.value,
        evidence_ids=list(record.evidence_ids),
        confidence=record.confidence,
        stale=record.status is MemoryStatus.SUPERSEDED,
        valid_until=record.valid_until,
    )


def build_context(
    role: WorkforceRole | str,
    brief: WorkerBrief,
    *,
    memory: ProjectMemoryStore | None = None,
    run_context: RunContextStore | None = None,
    available_evidence: set[str] | None = None,
    extra_caveats: list[str] | None = None,
    extra_limitations: list[str] | None = None,
) -> WorkerContext:
    """Assemble one bounded window, or refuse if it cannot carry what the task needs."""

    spec = get_role(role)
    budget = min(brief.context_budget_bytes, spec.context_budget_bytes)
    required = [str(item) for item in brief.inputs.get("required_evidence", [])]
    caveats = list(extra_caveats or [])
    limitations = list(extra_limitations or [])

    if available_evidence is not None:
        missing = [item for item in required if item not in available_evidence]
        if missing:
            raise InsufficientContextError(
                f"{brief.task_id}: required evidence {missing} is not in the run's evidence set"
            )

    excerpts: list[MemoryExcerpt] = []
    if memory is not None and brief.context_keys:
        found = memory.search(MemoryKeys.model_validate(brief.context_keys), limit=25)
        for record in found:
            if record.status is MemoryStatus.REJECTED:
                continue
            excerpts.append(_excerpt(record))
            caveats.extend(record.limitations)
    excerpts.sort(key=lambda item: (item.status != MemoryStatus.REVIEWED.value, -item.confidence))

    transcript = ""
    summarised = False
    if run_context is not None:
        transcript = run_context.transcript_text(brief.task_id.split("--")[0]) or ""
        if run_context.load(brief.task_id.split("--")[0]).summaries:
            summarised = True

    fixed = _size(
        f"{brief.task_id}|{brief.question}|{brief.objective}|{'|'.join(required)}|"
        f"{'|'.join(sorted(set(caveats)))}|{'|'.join(sorted(set(limitations)))}"
    )
    if fixed >= budget:
        raise InsufficientContextError(
            f"{brief.task_id}: the mandatory evidence and caveats need {fixed} bytes, "
            f"more than the {budget}-byte budget"
        )

    used = fixed
    kept: list[MemoryExcerpt] = []
    dropped_memory = 0
    for excerpt in excerpts:
        cost = _size(excerpt.statement) + _size(excerpt.record_id) + 40
        if used + cost > budget * 0.6:
            dropped_memory += 1
            continue
        kept.append(excerpt)
        used += cost
    if dropped_memory:
        limitations.append(
            f"{dropped_memory} memory records were left out to stay inside the context budget"
        )

    evidence_ids = list(required)
    for excerpt in kept:
        for evidence in excerpt.evidence_ids:
            if evidence not in evidence_ids:
                evidence_ids.append(evidence)
    for evidence in brief.inputs.get("evidence_ids", []) or []:
        if str(evidence) not in evidence_ids:
            evidence_ids.append(str(evidence))

    if transcript:
        remaining = max(0, budget - used - 64)
        if _size(transcript) > remaining:
            if remaining < 200:
                transcript = ""
            else:
                transcript = transcript[:remaining] + _TRUNCATION_MARKER
            limitations.append("the run transcript was truncated to fit the context budget")
            summarised = True
        used += _size(transcript)

    context = WorkerContext(
        task_id=brief.task_id,
        role=WorkforceRole(role),
        objective=brief.objective,
        question=brief.question,
        output_schema=brief.output_schema,
        memory=kept,
        evidence_ids=evidence_ids,
        required_evidence=required,
        transcript=transcript,
        caveats=_dedupe(caveats),
        tool_budget=min(brief.max_tool_calls, spec.max_tool_calls),
        budget_bytes=budget,
        bytes_used=used,
        summarised=summarised,
        dropped_memory=dropped_memory,
        limitations=_dedupe(limitations),
    )
    if context.bytes_used > budget:
        raise InsufficientContextError(
            f"{brief.task_id}: context uses {context.bytes_used} bytes against a {budget} budget"
        )
    return context


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


__all__ = ["MemoryExcerpt", "WorkerContext", "build_context"]
