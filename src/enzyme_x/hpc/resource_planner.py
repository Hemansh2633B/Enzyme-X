"""Resource-aware execution planner (Sprint 4A, §6).

Given a workload description and discovered hardware, produce an
executable plan: worker count, GPU assignment, CPU/memory allocation,
batch budgets, execution mode, and explicit limitations. Plans never
oversubscribe: one inference worker per GPU, CPU budgets bounded by
affinity count, and nested parallelism accounted for up front.

Estimates are labelled: ``estimated`` values derive from workload size
heuristics; ``measured`` values come from historical runs the caller
passes in (see :data:`HISTORY_KEYS`). The two are never blended silently.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.planning import plan_batches, shard_batches

WORKLOAD_TYPES = (
    "embedding",
    "structure_prediction",
    "structural_features",
    "training",
    "hyperparameter_optimization",
    "evaluation",
    "clustering",
    "structural_search",
)


def _affinity_cpus(hardware: dict[str, Any]) -> int:
    cpu = hardware.get("cpu") or {}
    affinity = cpu.get("affinity_count")
    if affinity:
        return int(affinity)
    return int(hardware.get("cpu_count") or 1)


def _available_ram(hardware: dict[str, Any]) -> int:
    memory = hardware.get("memory") or {}
    available = memory.get("available_bytes") or hardware.get("ram_bytes") or 0
    limit = memory.get("cgroup_limit_bytes")
    if limit:
        available = min(int(available), int(limit)) if available else int(limit)
    return int(available)


def plan_workload(
    workload_type: str,
    *,
    n_items: int = 0,
    total_residues: int = 0,
    lengths: list[int] | None = None,
    hardware: dict[str, Any] | None = None,
    model_kind: str = "small",
    requested_workers: int | None = None,
    max_residues_per_batch: int = 8192,
    history: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Produce a resource plan for one workload.

    ``model_kind``: small (<1B params), medium, large (GPU-class, one per GPU).
    ``history``: measured values keyed e.g. ``"embedding_items_per_second"``
    from previous runs; used to label estimates as measured-derived.
    """
    if workload_type not in WORKLOAD_TYPES:
        raise ValueError(f"unknown workload_type {workload_type!r}; expected {WORKLOAD_TYPES}")
    hw = hardware or discover_hardware()
    gpus = hw.get("gpus") or []
    gpu_count = len(gpus)
    cpus = _affinity_cpus(hw)
    ram_bytes = _available_ram(hw)
    history = history or {}

    limitations: list[str] = []
    mode = "local_cpu"
    gpu_assignment: list[int] = []
    if workload_type in {"embedding", "structure_prediction"} and gpu_count:
        mode = "single_gpu" if gpu_count == 1 else "multi_gpu"
        gpu_assignment = list(range(gpu_count))
    elif workload_type in {"embedding", "structure_prediction"}:
        limitations.append(
            "no GPU visible in discovery; plan falls back to CPU execution "
            "(correct, slower) — GPU mode requires nvidia-smi visibility"
        )

    if workload_type == "embedding":
        workers = gpu_count if gpu_count else min(cpus, 4)
        per_worker = (
            "one controlled inference worker per GPU" if gpu_count else "CPU worker processes"
        )
    elif workload_type == "structure_prediction":
        workers = gpu_count
        per_worker = "one prediction per GPU; independent targets distributed across GPUs"
        if gpu_count == 0:
            limitations.append("structure prediction without GPU is unavailable-fast-path only")
    elif workload_type == "hyperparameter_optimization":
        workers = max(1, cpus // 2)
        per_worker = (
            "bounded CPU trials; inner model n_jobs capped to avoid nested oversubscription"
        )
    else:
        workers = max(1, cpus - 1) if cpus > 1 else 1
        per_worker = "CPU-parallel workers bounded by affinity count minus headroom"
    if requested_workers is not None:
        workers = max(1, min(int(requested_workers), workers if workers else 1))
        limitations.append(f"worker count clamped by requested_workers={requested_workers}")

    # RAM guard: reserve 25% of available RAM for OS + coordinator.
    usable_ram_mb = int(ram_bytes * 0.75 / (1024 * 1024)) if ram_bytes else 0
    per_worker_mem_mb = usable_ram_mb // max(1, workers) if usable_ram_mb else 0
    if model_kind == "large" and per_worker_mem_mb and per_worker_mem_mb < 16384:
        limitations.append(
            f"large model may exceed per-worker RAM budget ({per_worker_mem_mb} MiB); "
            "reduce workers or provision more memory"
        )

    batch_plan: dict[str, Any] | None = None
    if lengths is not None:
        batches = plan_batches(
            lengths, max_residues_per_batch=max_residues_per_batch, max_batch_size=32
        )
        shards = shard_batches(batches, lengths, n_workers=max(1, workers))
        batch_plan = {
            "n_batches": len(batches),
            "n_shards": len(shards),
            "max_residues_per_batch": max_residues_per_batch,
            "shard_item_counts": [sum(len(b) for b in shard) for shard in shards],
            "basis": "measured lengths" if lengths else "empty",
        }

    estimate_kind = "measured_history" if history else "heuristic_estimate"
    estimate: dict[str, Any] = {"kind": estimate_kind}
    rate_key = f"{workload_type}_items_per_second"
    if rate_key in history and history[rate_key] > 0 and n_items:
        estimate["estimated_seconds"] = round(n_items / float(history[rate_key]), 3)
        estimate["rate_source"] = rate_key
    elif total_residues:
        estimate["note"] = "no historical throughput supplied; runtime not estimated"
    estimate["estimated_storage_bytes"] = _rough_storage_bytes(
        workload_type, n_items, total_residues
    )

    return {
        "workload_type": workload_type,
        "execution_mode": mode,
        "recommended_workers": workers,
        "worker_model": per_worker,
        "gpu_assignment": gpu_assignment,
        "gpu_count_visible": gpu_count,
        "cpu_allocation": {
            "cpus_available_affinity": cpus,
            "cpus_per_worker": max(1, cpus // max(1, workers)),
        },
        "memory": {
            "available_bytes": ram_bytes,
            "usable_budget_bytes": int(ram_bytes * 0.75) if ram_bytes else 0,
            "per_worker_mb": per_worker_mem_mb,
        },
        "batch_plan": batch_plan,
        "estimate": estimate,
        "limitations": limitations,
        "hardware_summary": {
            "recommended_profile": hw.get("recommended_profile"),
            "slurm_available": bool((hw.get("schedulers") or {}).get("sbatch")),
            "containers_available": [k for k, v in (hw.get("containers") or {}).items() if v],
        },
    }


def _rough_storage_bytes(workload_type: str, n_items: int, total_residues: int) -> int:
    """Order-of-magnitude artifact storage guess (labelled heuristic)."""
    if workload_type == "embedding":
        return int(n_items * 2560 * 4)  # fp32 vector upper bound
    if workload_type == "structure_prediction":
        return int(n_items * 2_000_000)
    if workload_type == "structural_features":
        return int(n_items * 50_000)
    return int(total_residues * 8)


def plan_gpu_assignment(
    n_tasks: int, hardware: dict[str, Any] | None = None, *, tasks_per_gpu: int = 1
) -> dict[str, Any]:
    """Assign independent tasks to visible GPUs (large models: 1 per GPU)."""
    hw = hardware or discover_hardware()
    gpus = hw.get("gpus") or []
    if not gpus:
        return {
            "mode": "cpu_fallback",
            "assignments": {},
            "limitations": ["no GPU visible; all tasks assigned to CPU plan"],
        }
    per_gpu = max(1, int(tasks_per_gpu))
    assignments: dict[int, list[int]] = {i: [] for i in range(len(gpus))}
    for task_index in range(n_tasks):
        gpu = (task_index // per_gpu) % len(gpus)
        assignments[gpu].append(task_index)
    return {
        "mode": "multi_gpu" if len(gpus) > 1 else "single_gpu",
        "gpu_names": [g.get("name") for g in gpus],
        "assignments": assignments,
        "limitations": [],
    }
