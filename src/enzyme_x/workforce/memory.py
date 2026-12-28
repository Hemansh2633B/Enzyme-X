"""The three memory stores: run context, project memory, and skills.

**A. Run context** (:class:`RunContextStore`) is temporary: task state plus a bounded
transcript. When the transcript exceeds its budget it is *offloaded* into a summary that
keeps every evidence id, execution id and caveat — dropping a caveat is not an option, so a
budget that cannot hold them raises :class:`InsufficientContextError` instead.

**B. Project memory** (:class:`ProjectMemoryStore`) is the reviewed record: source-backed
facts, measurements, protein dossiers, known contradictions, dataset caveats and experiment
outcomes. Three rules are enforced in code, not in prose:

1. every record references evidence ids or a run id (:class:`UnprovenancedMemoryError`);
2. a record is written as ``proposed``; only a human actor who is not the producer can
   ``approve`` it, and a low-confidence model summary cannot be approved at all
   (:class:`SelfApprovalError`, :class:`MemoryConfidenceError`);
3. superseded records stay on disk with their validity window and remain visible in
   :meth:`contradictions`, because a resolved contradiction is still part of the record.

**C. Skills** (:class:`SkillsLibrary`) are versioned playbooks with tests. An unversioned or
untested playbook is refused: a workflow nobody can test is not a reusable skill.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator

from enzyme_x.workforce.contracts import MemoryRecordView
from enzyme_x.workforce.semantics import (
    InsufficientContextError,
    MemoryConfidenceError,
    MemoryStatus,
    PlaybookError,
    RetentionDeniedError,
    SelfApprovalError,
    StrictModel,
    UnknownMemoryError,
    UnknownPlaybookError,
    UnprovenancedMemoryError,
    WorkforceError,
)
from enzyme_x.workforce.storage import JsonDirectory, JsonDocument

KEY_FIELDS: tuple[str, ...] = (
    "target",
    "protein",
    "accession",
    "publication",
    "substrate",
    "endpoint",
    "task",
    "fact_key",
)


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime | None = None) -> str:
    return (moment or _now()).isoformat()


class MemoryKeys(StrictModel):
    """Retrieval keys: a remembered fact must be findable by what it is about."""

    target: str | None = Field(default=None, max_length=120)
    protein: str | None = Field(default=None, max_length=120)
    accession: str | None = Field(default=None, max_length=120)
    publication: str | None = Field(default=None, max_length=200)
    substrate: str | None = Field(default=None, max_length=120)
    endpoint: str | None = Field(default=None, max_length=120)
    task: str | None = Field(default=None, max_length=120)
    fact_key: str | None = Field(default=None, max_length=120)
    extra: dict[str, str] = Field(default_factory=dict)

    def query(self) -> dict[str, str]:
        out = {name: value for name in KEY_FIELDS if (value := getattr(self, name))}
        out.update({f"extra.{k}": v for k, v in self.extra.items()})
        return out

    def subject(self) -> str:
        if self.fact_key:
            return self.fact_key
        parts = [f"{name}={getattr(self, name)}" for name in KEY_FIELDS if getattr(self, name)]
        return "|".join(parts) or "unkeyed"


class MemoryRecord(StrictModel):
    """One remembered statement with its provenance, validity window and trust status."""

    record_id: str
    project: str = "default"
    statement: str = Field(min_length=1, max_length=4000)
    keys: MemoryKeys = Field(default_factory=MemoryKeys)
    status: MemoryStatus = MemoryStatus.PROPOSED
    claim_class: str = Field(default="hypothesis", max_length=60)
    value: float | None = None
    unit: str | None = Field(default=None, max_length=60)
    evidence_ids: list[str] = Field(default_factory=list)
    execution_ids: list[str] = Field(default_factory=list)
    run_id: str | None = Field(default=None, max_length=120)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_source: str = Field(default="deterministic", max_length=40)
    produced_by: str = Field(default="", max_length=160)
    approved_by: str | None = Field(default=None, max_length=160)
    approved_at: str | None = None
    approval_note: str | None = Field(default=None, max_length=500)
    observed_at: str = Field(default_factory=_iso)
    valid_from: str = Field(default_factory=_iso)
    valid_until: str | None = None
    superseded_by: str | None = None
    supersedes: str | None = None
    limitations: list[str] = Field(default_factory=list)
    origin: str = Field(default="worker_report", max_length=60)

    @field_validator("confidence_source")
    @classmethod
    def _source(cls, value: str) -> str:
        allowed = {"deterministic", "model", "mixed", "unknown"}
        if value not in allowed:
            raise ValueError(f"confidence_source must be one of {sorted(allowed)}")
        return value

    def view(self) -> MemoryRecordView:
        return MemoryRecordView(
            record_id=self.record_id,
            status=self.status,
            statement=self.statement,
            keys=self.keys.query(),
            evidence_ids=list(self.evidence_ids),
            run_id=self.run_id,
            confidence=self.confidence,
            confidence_source=self.confidence_source,
            produced_by=self.produced_by,
            approved_by=self.approved_by,
            observed_at=self.observed_at,
            valid_from=self.valid_from,
            valid_until=self.valid_until,
            superseded_by=self.superseded_by,
            supersedes=self.supersedes,
            limitations=list(self.limitations),
        )


class RetentionPolicy(StrictModel):
    """Operator policy for deletion and pruning. Deletion is off unless an operator says so."""

    allow_delete: bool = False
    require_reason: bool = True
    retention_days: int | None = Field(default=None, ge=1, le=3650)
    max_records: int = Field(default=5000, ge=1, le=1_000_000)
    low_confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class ContradictionGroup(StrictModel):
    """A subject key with more than one live position."""

    fact_key: str
    record_ids: list[str] = Field(default_factory=list)
    positions: list[dict[str, Any]] = Field(default_factory=list)
    resolved: bool = False

    @property
    def live(self) -> bool:
        return not self.resolved


def _record_id(project: str, keys: MemoryKeys, statement: str, observed_at: str) -> str:
    digest = hashlib.sha256(
        f"{project}|{keys.subject()}|{statement.strip().lower()}|{observed_at}".encode()
    ).hexdigest()
    return f"mem-{digest[:16]}"


class ProjectMemoryStore:
    """Source-backed project memory with proposals, review, supersession and contradictions."""

    def __init__(
        self,
        project: str = "default",
        *,
        root: Path | None = None,
        policy: RetentionPolicy | None = None,
    ) -> None:
        self.project = project or "default"
        self.policy = policy or RetentionPolicy()
        self._doc: JsonDocument | None = None
        if root is not None:
            self._doc = JsonDirectory(Path(root)).document(f"memory-{self.project}", default=[])
        self._cache: list[MemoryRecord] = []
        self._loaded = False

    # -- persistence ------------------------------------------------------
    def _load(self) -> list[MemoryRecord]:
        if self._doc is not None:
            raw = self._doc.read() or []
            return [MemoryRecord.model_validate(item) for item in raw]
        return list(self._cache)

    def _save(self, records: list[MemoryRecord]) -> None:
        if self._doc is not None:
            self._doc.write([record.model_dump(mode="json") for record in records])
        else:
            self._cache = list(records)

    def _records(self) -> list[MemoryRecord]:
        if not self._loaded or self._doc is None:
            self._cache = self._load()
            self._loaded = True
        return list(self._cache)

    # -- writes -----------------------------------------------------------
    def propose(
        self,
        statement: str,
        *,
        keys: MemoryKeys | dict[str, Any] | None = None,
        evidence_ids: list[str] | None = None,
        execution_ids: list[str] | None = None,
        run_id: str | None = None,
        claim_class: str = "hypothesis",
        value: float | None = None,
        unit: str | None = None,
        confidence: float = 0.0,
        confidence_source: str = "deterministic",
        produced_by: str = "",
        limitations: list[str] | None = None,
        origin: str = "worker_report",
        supersedes: str | None = None,
        observed_at: str | None = None,
    ) -> MemoryRecord:
        key_model = keys if isinstance(keys, MemoryKeys) else MemoryKeys.model_validate(keys or {})
        evidence_ids = [item for item in (evidence_ids or []) if item]
        if not evidence_ids and not run_id:
            raise UnprovenancedMemoryError(
                "a remembered fact must reference evidence ids or a run id; "
                f"refusing to store {statement[:80]!r}"
            )
        moment = observed_at or _iso()
        record_id = _record_id(self.project, key_model, statement, moment)
        records = self._records()
        existing = next((item for item in records if item.record_id == record_id), None)
        if existing is not None:
            return existing
        record = MemoryRecord(
            record_id=record_id,
            project=self.project,
            statement=statement,
            keys=key_model,
            status=MemoryStatus.PROPOSED,
            claim_class=claim_class,
            value=value,
            unit=unit,
            evidence_ids=evidence_ids,
            execution_ids=[item for item in (execution_ids or []) if item],
            run_id=run_id,
            confidence=confidence,
            confidence_source=confidence_source,
            produced_by=produced_by,
            observed_at=moment,
            valid_from=moment,
            limitations=list(limitations or []),
            origin=origin,
            supersedes=supersedes,
        )
        records.append(record)
        self._prune(records)
        self._save(records)
        self._cache = records
        self._loaded = True
        return record

    def approve(
        self,
        record_id: str,
        *,
        approver: str,
        note: str = "",
        valid_from: str | None = None,
    ) -> MemoryRecord:
        """Promote a proposal to reviewed memory. Only a human, never the producer."""

        if not approver.strip():
            raise WorkforceError("approval requires a named human approver")
        records = self._records()
        record = next((item for item in records if item.record_id == record_id), None)
        if record is None:
            raise UnknownMemoryError(f"no memory record {record_id!r}")
        if record.status is MemoryStatus.SUPERSEDED:
            raise WorkforceError(f"{record_id} was superseded and cannot be re-approved")
        if record.produced_by and record.produced_by == approver:
            raise SelfApprovalError(
                f"{approver!r} produced {record_id} and may not approve it; "
                "approval has to come from a different actor"
            )
        if (
            record.confidence_source in {"model", "mixed"}
            and record.confidence < self.policy.low_confidence_threshold
        ):
            raise MemoryConfidenceError(
                f"{record_id} is a model summary at confidence {record.confidence:.2f}; "
                "it stays a proposal until a human re-derives it from evidence"
            )
        if record.status is MemoryStatus.REVIEWED:
            return record
        if record.status is MemoryStatus.REJECTED:
            raise WorkforceError(f"{record_id} was rejected; propose a new record instead")
        if record.supersedes:
            previous = next((item for item in records if item.record_id == record.supersedes), None)
            if previous is not None and previous.status is MemoryStatus.REVIEWED:
                previous.status = MemoryStatus.SUPERSEDED
                previous.superseded_by = record.record_id
                previous.valid_until = valid_from or _iso()
                record.supersedes = previous.record_id
        record.status = MemoryStatus.REVIEWED
        record.approved_by = approver
        record.approved_at = _iso()
        record.approval_note = note or None
        if valid_from:
            record.valid_from = valid_from
        self._save(records)
        self._cache = records
        return record

    def reject(self, record_id: str, *, actor: str, reason: str = "") -> MemoryRecord:
        records = self._records()
        record = next((item for item in records if item.record_id == record_id), None)
        if record is None:
            raise UnknownMemoryError(f"no memory record {record_id!r}")
        if record.produced_by and record.produced_by == actor:
            raise SelfApprovalError("a producer may not judge its own record")
        record.status = MemoryStatus.REJECTED
        record.approved_by = actor
        record.approved_at = _iso()
        record.approval_note = f"rejected: {reason}" if reason else "rejected"
        self._save(records)
        self._cache = records
        return record

    def supersede(
        self, old_id: str, new_id: str, *, actor: str, reason: str = ""
    ) -> tuple[MemoryRecord, MemoryRecord]:
        records = self._records()
        old = next((item for item in records if item.record_id == old_id), None)
        new = next((item for item in records if item.record_id == new_id), None)
        if old is None or new is None:
            raise UnknownMemoryError("both records must exist before supersession")
        if old.produced_by and old.produced_by == actor:
            raise SelfApprovalError("a producer may not retire its own record without review")
        if new.status is not MemoryStatus.REVIEWED:
            raise WorkforceError("the replacement record must be reviewed before it supersedes")
        if old.keys.subject() != new.keys.subject():
            raise WorkforceError("supersession must keep the same subject key")
        old.status = MemoryStatus.SUPERSEDED
        old.superseded_by = new.record_id
        old.valid_until = _iso()
        old.approval_note = f"superseded: {reason}" if reason else "superseded"
        new.supersedes = old.record_id
        new.valid_from = new.valid_from or _iso()
        self._save(records)
        self._cache = records
        return old, new

    def delete(self, record_id: str, *, actor: str, reason: str = "") -> None:
        if not self.policy.allow_delete:
            raise RetentionDeniedError(
                "deletion is disabled by the operator retention policy; "
                "supersede the record instead of erasing it"
            )
        if self.policy.require_reason and not reason.strip():
            raise RetentionDeniedError("deletion requires a written reason")
        records = self._records()
        remaining = [item for item in records if item.record_id != record_id]
        if len(remaining) == len(records):
            raise UnknownMemoryError(f"no memory record {record_id!r}")
        self._save(remaining)
        self._cache = remaining

    # -- reads ------------------------------------------------------------
    def all(self) -> list[MemoryRecord]:
        return self._records()

    def get(self, record_id: str) -> MemoryRecord:
        record = next((item for item in self._records() if item.record_id == record_id), None)
        if record is None:
            raise UnknownMemoryError(f"no memory record {record_id!r}")
        return record

    def search(
        self,
        query: MemoryKeys | dict[str, Any] | None = None,
        *,
        statuses: set[MemoryStatus] | None = None,
        include_superseded: bool = True,
        limit: int = 25,
        text: str | None = None,
    ) -> list[MemoryRecord]:
        key_query = (
            query.query()
            if isinstance(query, MemoryKeys)
            else (query or {})
            if not isinstance(query, MemoryKeys)
            else {}
        )
        if isinstance(query, MemoryKeys):
            key_query = query.query()
        elif query:
            key_query = {
                name: value
                for name, value in MemoryKeys.model_validate(query).query().items()
                if value
            }
        else:
            key_query = {}
        results: list[MemoryRecord] = []
        for record in self._records():
            if record.status is MemoryStatus.SUPERSEDED and not include_superseded:
                continue
            if statuses is not None and record.status not in statuses:
                continue
            if key_query:
                own = record.keys.query()
                if not all(own.get(name) == value for name, value in key_query.items()):
                    continue
            if text and text.lower() not in record.statement.lower():
                continue
            results.append(record)
        results.sort(key=lambda item: (item.observed_at, item.record_id), reverse=True)
        return results[:limit]

    def current(self, fact_key: str) -> list[MemoryRecord]:
        """Live (reviewed or proposed) records for a subject key, newest first."""

        records = self.search({"fact_key": fact_key}, statuses=None)
        return [item for item in records if item.status is not MemoryStatus.SUPERSEDED]

    def contradictions(self) -> list[ContradictionGroup]:
        """Subject keys carrying more than one live position. Never hidden, never voted away."""

        groups: dict[str, list[MemoryRecord]] = {}
        for record in self._records():
            if record.status in {MemoryStatus.SUPERSEDED, MemoryStatus.REJECTED}:
                continue
            groups.setdefault(record.keys.subject(), []).append(record)
        out: list[ContradictionGroup] = []
        for subject, records in sorted(groups.items()):
            if len(records) < 2:
                continue
            positions: list[dict[str, Any]] = []
            seen: set[tuple[Any, str]] = set()
            for record in records:
                if record.value is not None and record.unit:
                    position: tuple[Any, str] = (round(float(record.value), 6), record.unit.lower())
                else:
                    position = (record.statement.strip().lower(), "")
                if position not in seen:
                    seen.add(position)
                    positions.append(
                        {
                            "record_id": record.record_id,
                            "statement": record.statement,
                            "value": record.value,
                            "unit": record.unit,
                            "status": record.status.value,
                            "evidence_ids": list(record.evidence_ids),
                            "task": record.keys.task,
                        }
                    )
            if len(positions) > 1:
                out.append(
                    ContradictionGroup(
                        fact_key=subject,
                        record_ids=[item.record_id for item in records],
                        positions=positions,
                    )
                )
        return out

    def stats(self) -> dict[str, Any]:
        records = self._records()
        counts: dict[str, int] = {}
        for record in records:
            counts[record.status.value] = counts.get(record.status.value, 0) + 1
        return {
            "project": self.project,
            "records": len(records),
            "by_status": counts,
            "contradictions": len(self.contradictions()),
            "policy": self.policy.model_dump(),
        }

    def _prune(self, records: list[MemoryRecord]) -> None:
        if len(records) <= self.policy.max_records:
            return
        overflow = len(records) - self.policy.max_records
        ordered = sorted(records, key=lambda item: item.observed_at)
        drop: set[str] = set()
        for record in ordered:
            if overflow <= 0:
                break
            if record.status is MemoryStatus.PROPOSED:
                drop.add(record.record_id)
                overflow -= 1
        records[:] = [item for item in records if item.record_id not in drop]

    def prune_expired(self, *, as_of: datetime | None = None) -> int:
        """Apply the retention window to superseded records only."""

        if not self.policy.retention_days:
            return 0
        cutoff = (as_of or _now()) - timedelta(days=self.policy.retention_days)
        records = self._records()
        kept = []
        removed = 0
        for record in records:
            stale = record.status is MemoryStatus.SUPERSEDED
            reference = record.valid_until or record.observed_at
            try:
                observed = datetime.fromisoformat(reference)
            except ValueError:  # pragma: no cover - defensive
                observed = _now()
            if stale and observed < cutoff:
                removed += 1
                continue
            kept.append(record)
        if removed:
            self._save(kept)
            self._cache = kept
        return removed


class TranscriptEntry(StrictModel):
    kind: str = Field(default="note", max_length=40)
    actor: str = Field(default="", max_length=120)
    text: str = Field(min_length=1, max_length=6000)
    evidence_ids: list[str] = Field(default_factory=list)
    execution_ids: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    pinned: bool = False
    at: str = Field(default_factory=_iso)


class ContextSummary(StrictModel):
    summary: str = Field(default="", max_length=4000)
    evidence_ids: list[str] = Field(default_factory=list)
    execution_ids: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    dropped_entries: int = 0
    at: str = Field(default_factory=_iso)


class RunContext(StrictModel):
    run_id: str
    objective: str = ""
    entries: list[TranscriptEntry] = Field(default_factory=list)
    summaries: list[ContextSummary] = Field(default_factory=list)
    task_state: dict[str, Any] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=_iso)


class RunContextStore:
    """Temporary per-run state and a bounded transcript (store A)."""

    def __init__(self, root: Path | None = None) -> None:
        self._dir = JsonDirectory(Path(root)) if root is not None else None
        self._memory: dict[str, RunContext] = {}

    def _doc(self, run_id: str) -> JsonDocument | None:
        return None if self._dir is None else self._dir.document(f"run-{run_id}", default={})

    def start(self, run_id: str, objective: str = "") -> RunContext:
        doc = self._doc(run_id)
        if doc is not None and doc.path.exists():
            return RunContext.model_validate(doc.read())
        context = RunContext(run_id=run_id, objective=objective)
        self.save(context)
        return context

    def load(self, run_id: str) -> RunContext:
        doc = self._doc(run_id)
        if doc is not None:
            raw = doc.read() or {}
            if not raw:
                return RunContext(run_id=run_id)
            return RunContext.model_validate(raw)
        return self._memory.get(run_id, RunContext(run_id=run_id))

    def save(self, context: RunContext) -> RunContext:
        context.updated_at = _iso()
        doc = self._doc(context.run_id)
        if doc is not None:
            doc.write(context.model_dump(mode="json"))
        else:
            self._memory[context.run_id] = context
        return context

    def append(self, run_id: str, entry: TranscriptEntry) -> RunContext:
        context = self.load(run_id)
        context.entries.append(entry)
        return self.save(context)

    def set_task_state(self, run_id: str, task_id: str, value: dict[str, Any]) -> RunContext:
        context = self.load(run_id)
        context.task_state[task_id] = value
        return self.save(context)

    def clear(self, run_id: str) -> None:
        doc = self._doc(run_id)
        if doc is not None and doc.path.exists():
            doc.write({})
        self._memory.pop(run_id, None)

    def transcript_text(self, run_id: str) -> str:
        context = self.load(run_id)
        parts = [item.summary for item in context.summaries]
        parts.extend(f"[{entry.kind}] {entry.actor}: {entry.text}" for entry in context.entries)
        return "\n".join(part for part in parts if part)

    def offload(
        self, run_id: str, *, keep_entries: int = 6, min_caveats: bool = True
    ) -> ContextSummary:
        """Collapse the oldest transcript entries into a summary that keeps every id."""

        context = self.load(run_id)
        if len(context.entries) <= keep_entries:
            return ContextSummary(summary="", dropped_entries=0)
        dropped = context.entries[:-keep_entries]
        kept = context.entries[-keep_entries:]
        evidence_ids = [item for entry in dropped for item in entry.evidence_ids]
        execution_ids = [item for entry in dropped for item in entry.execution_ids]
        caveats = [item for entry in dropped for item in entry.caveats]
        if min_caveats:
            preserved = set(caveats)
            for entry in kept:
                preserved.update(entry.caveats)
            caveats = sorted(preserved)
        summary_text = " | ".join(f"{entry.actor}: {entry.text[:160]}" for entry in dropped)
        summary = ContextSummary(
            summary=f"({len(dropped)} earlier entries) {summary_text}"[:4000],
            evidence_ids=sorted(set(evidence_ids)),
            execution_ids=sorted(set(execution_ids)),
            caveats=caveats,
            dropped_entries=len(dropped),
        )
        context.summaries.append(summary)
        context.entries = kept
        self.save(context)
        return summary

    def require_budget(self, run_id: str, *, max_bytes: int, must_keep: list[str]) -> None:
        """Refuse to continue when the mandatory evidence cannot fit the budget."""

        text = self.transcript_text(run_id)
        mandatory = sum(len(item) + 1 for item in must_keep)
        if mandatory > max_bytes:
            raise InsufficientContextError(
                f"mandatory evidence ids need {mandatory} bytes but the budget is {max_bytes}"
            )
        if len(text.encode("utf-8")) + mandatory > max_bytes:
            self.offload(run_id)
            text = self.transcript_text(run_id)
            if len(text.encode("utf-8")) + mandatory > max_bytes:
                raise InsufficientContextError(
                    "the transcript cannot be summarised within the context budget without "
                    "losing caveats"
                )


class Playbook(StrictModel):
    """A versioned, tested workflow instruction (store C)."""

    name: str = Field(min_length=1, max_length=120)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    role: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=1000)
    steps: list[str] = Field(default_factory=list)
    tests: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    checksum: str = ""
    created_at: str = Field(default_factory=_iso)

    @field_validator("tests")
    @classmethod
    def _tests_required(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("a playbook without a test is not a reusable skill")
        return value

    def with_checksum(self) -> Playbook:
        digest = hashlib.sha256(
            f"{self.name}|{self.version}|{'|'.join(self.steps)}".encode()
        ).hexdigest()[:16]
        self.checksum = digest
        return self


class SkillsLibrary:
    """Register and load versioned playbooks; refuses untested or unversioned ones."""

    def __init__(self, root: Path | None = None) -> None:
        self._dir = JsonDirectory(Path(root)) if root is not None else None
        self._memory: dict[str, list[dict[str, Any]]] = {}

    def _key(self, role: str, name: str) -> str:
        return f"{role}--{name}"

    def register(self, playbook: Playbook) -> Playbook:
        if not playbook.tests:
            raise PlaybookError("a playbook must declare at least one test")
        playbook.with_checksum()
        key = self._key(playbook.role, playbook.name)
        existing = self._load(key)
        for item in existing:
            if item.get("version") == playbook.version:
                if item.get("checksum") != playbook.checksum:
                    raise PlaybookError(
                        f"{playbook.name} v{playbook.version} already exists with different "
                        "content; bump the version instead of editing history"
                    )
                return Playbook.model_validate(item)
        existing.append(playbook.model_dump(mode="json"))
        self._save(key, existing)
        return playbook

    def _load(self, key: str) -> list[dict[str, Any]]:
        doc = None if self._dir is None else self._dir.document(f"skill-{key}", default=[])
        if doc is not None:
            return list(doc.read() or [])
        return list(self._memory.get(key, []))

    def _save(self, key: str, payload: list[dict[str, Any]]) -> None:
        doc = None if self._dir is None else self._dir.document(f"skill-{key}", default=[])
        if doc is not None:
            doc.write(payload)
        else:
            self._memory[key] = payload

    def versions(self, role: str, name: str) -> list[str]:
        return sorted(item["version"] for item in self._load(self._key(role, name)))

    def load(self, role: str, name: str, version: str | None = None) -> Playbook:
        items = self._load(self._key(role, name))
        if not items:
            raise UnknownPlaybookError(f"no playbook {name!r} for role {role!r}")
        if version is None:
            items = sorted(items, key=lambda item: item["version"])
            return Playbook.model_validate(items[-1])
        for item in items:
            if item.get("version") == version:
                return Playbook.model_validate(item)
        raise UnknownPlaybookError(f"{name!r} has no version {version!r} for {role!r}")

    def list(self, role: str | None = None) -> list[dict[str, Any]]:
        keys: list[str] = []
        if self._dir is not None:
            keys = [
                key.removeprefix("skill-")
                for key in self._dir.keys()  # noqa: SIM118 - JsonDirectory, not a dict
                if key.startswith("skill-")
            ]
        else:
            keys = list(self._memory)
        out: list[dict[str, Any]] = []
        for key in keys:
            role_name, _, name = key.partition("--")
            if role and role_name != role:
                continue
            for item in self._load(key):
                out.append(
                    {
                        "role": role_name,
                        "name": name,
                        "version": item.get("version"),
                        "tests": item.get("tests", []),
                        "checksum": item.get("checksum"),
                    }
                )
        return sorted(out, key=lambda item: (item["role"], item["name"], item["version"]))


__all__ = [
    "KEY_FIELDS",
    "ContextSummary",
    "ContradictionGroup",
    "MemoryKeys",
    "MemoryRecord",
    "Playbook",
    "ProjectMemoryStore",
    "RetentionPolicy",
    "RunContext",
    "RunContextStore",
    "SkillsLibrary",
    "TranscriptEntry",
]
