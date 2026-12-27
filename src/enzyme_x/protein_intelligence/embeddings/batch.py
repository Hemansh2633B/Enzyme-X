"""Batched embedding engine (Sprint 2/3 Phase B).

The pre-existing batch path looped over identifiers calling
``embed_sequence`` one protein at a time. This engine instead:

1. length-buckets cache-miss sequences (longest-match padding is avoided
   by grouping similar lengths, as the HPC planner already does);
2. calls the adapter's ``embed_batch`` once per bucket — adapters such as
   ESMC (padded batching) and ESM-2 (bucketed windows) batch natively,
   others fall back to their default sequential ``embed_batch``;
3. isolates failures per record: a failing bucket retries item-by-item,
   and a failing item never aborts its neighbours;
4. preserves input order in outcomes regardless of bucketing.

The engine is database-free (pure adapter orchestration) so it is fully
unit-testable with fakes; persistence stays in the service layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from enzyme_x.protein_intelligence.embeddings.base import (
    EmbeddingResult,
    ProteinEmbeddingModel,
)


@dataclass
class EmbeddingBatchItem:
    """One unit of engine work (identifier + normalized sequence)."""

    key: str
    sequence: str
    index: int


@dataclass
class BatchItemOutcome:
    """Per-item engine result: exactly one of result/error is set."""

    key: str
    index: int
    result: EmbeddingResult | None = None
    error: str | None = None
    batch_id: int | None = None
    batched: bool = False


@dataclass
class BatchPlan:
    """Length-bucketed execution plan (for logging/provenance)."""

    batches: list[list[EmbeddingBatchItem]] = field(default_factory=list)
    total_residues: int = 0
    max_residues_per_batch: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_count": len(self.batches),
            "batch_sizes": [len(b) for b in self.batches],
            "total_residues": self.total_residues,
            "max_residues_per_batch": self.max_residues_per_batch,
        }


def plan_embedding_batches(
    items: list[EmbeddingBatchItem],
    *,
    batch_size: int,
    max_residues_per_batch: int | None = None,
) -> BatchPlan:
    """Group items into length-homogeneous batches (stable, order-safe)."""
    ordered = sorted(items, key=lambda it: (len(it.sequence), it.index))
    batches: list[list[EmbeddingBatchItem]] = []
    current: list[EmbeddingBatchItem] = []
    current_max = 0
    for item in ordered:
        length = len(item.sequence)
        new_max = max(current_max, length)
        over_count = len(current) + 1 > max(1, batch_size)
        over_residues = (
            max_residues_per_batch is not None
            and current
            and new_max * (len(current) + 1) > max_residues_per_batch
        )
        if current and (over_count or over_residues):
            batches.append(current)
            current = []
            current_max = 0
            new_max = length
        current.append(item)
        current_max = new_max
    if current:
        batches.append(current)
    return BatchPlan(
        batches=batches,
        total_residues=sum(len(it.sequence) for it in items),
        max_residues_per_batch=max((max(len(it.sequence) for it in b) for b in batches), default=0),
    )


def run_embedding_batches(
    adapter: ProteinEmbeddingModel,
    items: list[EmbeddingBatchItem],
    *,
    batch_size: int,
    max_residues_per_batch: int | None = None,
) -> tuple[list[BatchItemOutcome], BatchPlan]:
    """Embed all items with per-record failure isolation.

    Returns outcomes in the *original input order* plus the plan used.
    A bucket-level failure retries items one-by-one through
    ``embed_sequence``; item failures are recorded, never raised.
    """
    plan = plan_embedding_batches(
        items, batch_size=batch_size, max_residues_per_batch=max_residues_per_batch
    )
    outcomes: dict[int, BatchItemOutcome] = {}
    for batch_id, batch in enumerate(plan.batches):
        sequences = [it.sequence for it in batch]
        results: list[EmbeddingResult] | None = None
        if len(sequences) > 1:
            try:
                candidate = adapter.embed_batch(sequences)
                if len(candidate) == len(sequences):
                    results = candidate
            except Exception:  # noqa: BLE001 - fall back to per-item below
                results = None
        if results is not None:
            for item, result in zip(batch, results, strict=True):
                outcomes[item.index] = BatchItemOutcome(
                    key=item.key,
                    index=item.index,
                    result=result,
                    batch_id=batch_id,
                    batched=True,
                )
            continue
        for item in batch:
            try:
                result = adapter.embed_sequence(item.sequence)
                outcomes[item.index] = BatchItemOutcome(
                    key=item.key,
                    index=item.index,
                    result=result,
                    batch_id=batch_id,
                    batched=False,
                )
            except Exception as exc:  # noqa: BLE001 - per-record isolation
                outcomes[item.index] = BatchItemOutcome(
                    key=item.key, index=item.index, error=str(exc), batch_id=batch_id
                )
    ordered_outcomes = [outcomes[it.index] for it in items]
    return ordered_outcomes, plan
