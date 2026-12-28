"""Resolving worker disagreements by evidence, never by majority.

When two specialists return different numbers for the same subject, the supervisor cannot
choose by counting: three workers repeating one unverified claim are not evidence against a
single worker holding a measured record. :func:`resolve` therefore looks up the evidence each
position cites and decides on that basis:

* exactly one position rests on verified, current evidence → resolved for that position, even
  if it is the minority;
* several positions rest on verified evidence → unresolved; both stay visible, because the
  disagreement is real and a human has to arbitrate it;
* nobody cites verified evidence → the question needs evidence, not an answer.

``vote_count`` and ``majority_would_have_chosen`` are recorded so the record shows what a vote
*would* have said. They are deliberately not inputs to the verdict.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import Field

from enzyme_x.workforce.contracts import (
    Disagreement,
    Resolution,
    WorkerReport,
    WorkforceRun,
)
from enzyme_x.workforce.memory import ProjectMemoryStore
from enzyme_x.workforce.semantics import (
    ConflictVerdict,
    MemoryStatus,
    StrictModel,
)


class EvidenceFact(StrictModel):
    """What the run knows about one evidence id when arbitrating a disagreement."""

    evidence_id: str
    source: str = ""
    verified: bool = False
    claim_class: str = "unknown"
    observed_at: str | None = None
    superseded: bool = False
    note: str = ""


class Position(StrictModel):
    task_id: str
    role: str
    statement: str
    value: float | None = None
    unit: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)

    def fingerprint(self) -> tuple[Any, str]:
        if self.value is not None and self.unit:
            return (round(float(self.value), 6), self.unit.lower())
        return (self.statement.strip().lower(), "")


def _positions(report: WorkerReport) -> list[Position]:
    payload = report.payload or {}
    out: list[Position] = []

    def build(
        fact_key: str,
        statement: str,
        evidence_ids: list[str],
        value: float | None,
        unit: str | None,
    ) -> None:
        out.append(
            Position(
                task_id=report.task_id,
                role=report.role.value,
                statement=f"{fact_key}: {statement}" if fact_key else statement,
                value=value,
                unit=unit,
                evidence_ids=[item for item in evidence_ids if item],
            )
        )

    for measurement in payload.get("measurements", []) or []:
        if not isinstance(measurement, dict):
            continue
        build(
            str(measurement.get("fact_key") or ""),
            str(measurement.get("statement") or ""),
            list(measurement.get("evidence_ids") or []) + list(report.evidence_ids),
            measurement.get("value"),
            measurement.get("unit"),
        )
    for claim in payload.get("claims", []) or []:
        if not isinstance(claim, dict):
            continue
        measurement = claim.get("measurement") or {}
        fact_key = str(measurement.get("fact_key") or "")
        if not fact_key:
            continue
        build(
            fact_key,
            str(claim.get("statement") or ""),
            [
                str(citation.get("evidence_id"))
                for citation in claim.get("citations", [])
                if isinstance(citation, dict) and citation.get("evidence_id")
            ]
            + list(report.evidence_ids),
            measurement.get("value"),
            measurement.get("unit"),
        )
    return out


def find_disagreements(
    reports: list[WorkerReport], *, extra_positions: list[Position] | None = None
) -> list[Disagreement]:
    """Group positions by fact key and keep the keys with more than one distinct position."""

    buckets: dict[str, list[Position]] = {}
    for report in reports:
        for position in _positions(report):
            buckets.setdefault(position.statement.split(":")[0].strip(), []).append(position)
    for position in extra_positions or []:
        buckets.setdefault(position.statement.split(":")[0].strip(), []).append(position)

    out: list[Disagreement] = []
    for fact_key, positions in sorted(buckets.items()):
        if not fact_key:
            continue
        if len({position.fingerprint() for position in positions}) < 2:
            continue
        votes = Counter(position.statement for position in positions)
        out.append(
            Disagreement(
                fact_key=fact_key,
                positions=[position.model_dump() for position in positions],
                tasks=sorted({position.task_id for position in positions}),
                vote_count=dict(votes),
            )
        )
    return out


def resolve(
    disagreement: Disagreement,
    *,
    evidence_index: dict[str, EvidenceFact] | None = None,
    memory: ProjectMemoryStore | None = None,
) -> Resolution:
    """Decide a disagreement from the evidence each side cites."""

    index = dict(evidence_index or {})
    if memory is not None:
        for record in memory.all():
            for evidence_id in record.evidence_ids:
                known = index.setdefault(evidence_id, EvidenceFact(evidence_id=evidence_id))
                if record.status is MemoryStatus.SUPERSEDED:
                    known.superseded = True
                elif record.status is MemoryStatus.REVIEWED and record.confidence >= 0.5:
                    known.verified = True
                if known.claim_class == "unknown":
                    known.claim_class = record.claim_class
                known.observed_at = known.observed_at or record.observed_at

    verified: dict[str, list[str]] = {}
    inspected: list[str] = []
    for raw in disagreement.positions:
        position = Position.model_validate(raw)
        inspected.append(position.task_id)
        for evidence_id in position.evidence_ids:
            record_fact = index.get(evidence_id)
            if record_fact is None:
                continue
            if record_fact.verified and not record_fact.superseded:
                verified.setdefault(position.task_id, []).append(evidence_id)

    votes = Counter(Position.model_validate(raw).statement for raw in disagreement.positions)
    majority = votes.most_common(1)[0][0] if votes else None
    majority_is_a_vote = majority is not None and votes[majority] > 1
    evidence_checked = sorted({item for ids in verified.values() for item in ids})

    if len(verified) == 1:
        winner = next(iter(verified))
        return Resolution(
            fact_key=disagreement.fact_key,
            verdict=ConflictVerdict.RESOLVED,
            winner_task=winner,
            reason=(
                f"only {winner} cites verified, current evidence "
                f"({', '.join(verified[winner])}); worker counts were not consulted"
            ),
            evidence_checked=evidence_checked,
            inspected_tasks=inspected,
            majority_would_have_chosen=majority if majority_is_a_vote else None,
        )
    if len(verified) > 1:
        return Resolution(
            fact_key=disagreement.fact_key,
            verdict=ConflictVerdict.UNRESOLVED,
            reason=(
                f"{len(verified)} tasks cite verified evidence that disagrees "
                f"({sorted(verified)}); both positions stay visible for human arbitration"
            ),
            evidence_checked=evidence_checked,
            inspected_tasks=inspected,
            majority_would_have_chosen=majority if majority_is_a_vote else None,
        )
    return Resolution(
        fact_key=disagreement.fact_key,
        verdict=ConflictVerdict.NEEDS_EVIDENCE,
        reason=("no position cites verified evidence; the run needs a measurement, not a decision"),
        evidence_checked=[],
        inspected_tasks=inspected,
        majority_would_have_chosen=majority if majority_is_a_vote else None,
    )


def resolve_run(
    run: WorkforceRun,
    *,
    evidence_index: dict[str, EvidenceFact] | None = None,
    memory: ProjectMemoryStore | None = None,
    extra_positions: list[Position] | None = None,
) -> tuple[list[Disagreement], list[Resolution]]:
    disagreements = find_disagreements(run.reports, extra_positions=extra_positions)
    resolutions = [
        resolve(item, evidence_index=evidence_index, memory=memory) for item in disagreements
    ]
    return disagreements, resolutions


def descriptor(report: WorkerReport) -> str:
    """Short label used in synthesis support lists."""

    return f"{report.role.value}:{report.task_id}"


__all__ = [
    "EvidenceFact",
    "Position",
    "descriptor",
    "find_disagreements",
    "resolve",
    "resolve_run",
]
