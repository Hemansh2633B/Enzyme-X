"""Length-bucketed batch planning and worker sharding (Phase 7).

Pure functions (no I/O, no model imports) so scheduling behaviour is unit
testable without GPUs. Batches respect a *residue budget* (sum of sequence
lengths) rather than a fixed count, which bounds padded-token waste and
activation memory; batches are then load-balanced across workers with a
longest-processing-time-first greedy assignment.
"""

from __future__ import annotations


def plan_batches(
    lengths: list[int],
    *,
    max_residues_per_batch: int = 8192,
    max_batch_size: int = 32,
) -> list[list[int]]:
    """Group sequence indices into length-homogeneous batches.

    Indices are sorted by length (longest first) and greedily packed:
    a new sequence joins the first open batch only if the residue budget
    and batch-size cap allow it, otherwise a new batch starts. A single
    sequence longer than the budget forms its own (over-budget) batch —
    callers must window such sequences inside the adapter.
    """
    if max_residues_per_batch < 1 or max_batch_size < 1:
        raise ValueError("batch budgets must be >= 1")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    totals: list[int] = []
    for idx in order:
        length = int(lengths[idx])
        placed = False
        for b in range(len(batches)):
            if len(batches[b]) < max_batch_size and totals[b] + length <= max_residues_per_batch:
                batches[b].append(idx)
                totals[b] += length
                placed = True
                break
        if not placed:
            batches.append([idx])
            totals.append(length)
    return batches


def shard_batches(
    batches: list[list[int]],
    lengths: list[int],
    *,
    n_workers: int = 1,
) -> list[list[list[int]]]:
    """Assign whole batches to workers (LPT greedy on total residues).

    Returns one list of batches per worker. Worker 0..n-1 shards are
    independent: sequences are never split across workers, so per-item
    artifacts remain resumable without coordination.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    shards: list[list[list[int]]] = [[] for _ in range(n_workers)]
    loads = [0] * n_workers
    ordered = sorted(batches, key=lambda b: (-sum(int(lengths[i]) for i in b), b[0] if b else 0))
    for batch in ordered:
        worker = min(range(n_workers), key=lambda w: (loads[w], w))
        shards[worker].append(batch)
        loads[worker] += sum(int(lengths[i]) for i in batch)
    return shards
