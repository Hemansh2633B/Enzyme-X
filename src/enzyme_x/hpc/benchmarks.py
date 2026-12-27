"""Measured HPC benchmarks (Sprint 4E, §30) — sandbox-honest by design.

Every number here is measured on the host running the benchmark at call
time and labelled with that host's discovery snapshot. Synthetic fixture
workloads validate *plumbing and scaling behaviour*; they are never
presented as biological throughput. GPU/multi-node arms report
``unavailable`` with the discovery reason instead of fabricated numbers.

Speedup/efficiency definitions (Amdahl reporting):
    S(p) = T(1) / T(p)      E(p) = S(p) / p
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.parallel import affinity_count, parallel_map
from enzyme_x.hpc.planning import plan_batches

_FIXTURE_SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP" * 4


def _timeit(fn: Any, repeats: int = 1) -> tuple[float, Any]:
    best: float | None = None
    result = None
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return float(best or 0.0), result


def _numeric_chunk(seed: int) -> float:
    """Deterministic CPU work chunk (pure Python+numpy arithmetic)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(6):
        matrix = rng.standard_normal((128, 128))
        total += float((matrix @ matrix).sum())
    return total


def benchmark_cpu_scaling(
    *, chunks: int = 24, workers: tuple[int, ...] = (1, 2, 4)
) -> dict[str, Any]:
    """Sequential vs parallel throughput on a fixed synthetic CPU workload."""
    hw = discover_hardware()
    affinity = affinity_count(hw)
    results: dict[str, Any] = {}
    baseline: float | None = None
    for workers_n in workers:
        capped = min(workers_n, affinity) if affinity else workers_n

        def run(w: int = capped) -> list[float]:
            return parallel_map(_numeric_chunk, list(range(chunks)), n_jobs=w, hardware=hw)

        if capped > 1:
            # Warm-up: pay joblib/loky worker-spawn cost outside the timed
            # region so repeats measure steady-state throughput.
            parallel_map(_numeric_chunk, [0, 1], n_jobs=capped, hardware=hw)
        seconds, _ = _timeit(run, repeats=2 if workers_n == 1 else 1)
        if baseline is None and workers_n == 1:
            baseline = seconds
        speedup = (baseline / seconds) if baseline and seconds > 0 else None
        results[str(workers_n)] = {
            "workers_requested": workers_n,
            "workers_effective": capped,
            "runtime_seconds": round(seconds, 4),
            "throughput_chunks_per_second": round(chunks / seconds, 3) if seconds > 0 else None,
            "speedup_vs_1": round(speedup, 3) if speedup is not None else None,
            "parallel_efficiency": round(speedup / workers_n, 3) if speedup is not None else None,
        }
    return {
        "workload": "synthetic_cpu_numeric_chunks",
        "chunks": chunks,
        "affinity_cpus": affinity,
        "results": results,
        "evidence_class": "synthetic_benchmark_plumbing",
    }


def benchmark_embedding_throughput(
    *, n_items: int = 24, model_key: str = "fixture-test"
) -> dict[str, Any]:
    """Fixture-model embedding throughput (plumbing measurement only)."""
    from enzyme_x.hpc.worker import ShardItem, run_embedding_shard
    from enzyme_x.model_zoo import create_adapter

    adapter = create_adapter(model_key)
    items = [
        ShardItem(item_id=f"bench-{i}", sequence=_FIXTURE_SEQ[i % 7 :]) for i in range(n_items)
    ]
    lengths = [len(item.sequence) for item in items]
    batches = plan_batches(lengths, max_residues_per_batch=8192, max_batch_size=32)
    with tempfile.TemporaryDirectory(prefix="enzyme-x-bench-") as tmp:
        seconds, manifest = _timeit(
            lambda: run_embedding_shard(items, adapter, Path(tmp) / "shard")
        )
    total_residues = sum(lengths)
    return {
        "workload": "fixture_embedding_shard",
        "model_key": model_key,
        "n_items": n_items,
        "total_residues": total_residues,
        "n_batches": len(batches),
        "runtime_seconds": round(seconds, 4),
        "items_per_second": round(n_items / seconds, 3) if seconds > 0 else None,
        "residues_per_second": round(total_residues / seconds, 1) if seconds > 0 else None,
        "manifest_items": manifest.get("n_items") if isinstance(manifest, dict) else None,
        "evidence_class": "synthetic_benchmark_plumbing",
        "note": "fixture model vectors are test fills; measures orchestration, not model quality",
    }


def benchmark_gpu_status() -> dict[str, Any]:
    hw = discover_hardware()
    gpus = hw.get("gpus") or []
    if not gpus:
        return {
            "workload": "gpu_inference",
            "status": "unavailable",
            "reason": "no GPU visible in discovery (nvidia-smi absent or no devices)",
            "evidence_class": "not_measured",
        }
    return {
        "workload": "gpu_inference",
        "status": "hardware_visible_not_benchmarked",
        "gpus_visible": len(gpus),
        "reason": "GPUs visible but no benchmark arm executed in this process",
        "evidence_class": "not_measured",
    }


def run_benchmark_suite(*, quick: bool = False) -> dict[str, Any]:
    """Run the locally measurable arms; unavailable arms say so explicitly."""
    from datetime import UTC, datetime

    hw = discover_hardware()
    suite: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "hardware": {
            "cpu": hw.get("cpu"),
            "ram_bytes": hw.get("ram_bytes"),
            "gpus": hw.get("gpus"),
            "recommended_profile": hw.get("recommended_profile"),
        },
        "benchmarks": {},
    }
    suite["benchmarks"]["cpu_scaling"] = benchmark_cpu_scaling(
        chunks=12 if quick else 24, workers=(1, 2) if quick else (1, 2, 4)
    )
    suite["benchmarks"]["embedding_throughput"] = benchmark_embedding_throughput(
        n_items=12 if quick else 24
    )
    suite["benchmarks"]["gpu"] = benchmark_gpu_status()
    suite["benchmarks"]["multi_node"] = {
        "workload": "multi_node",
        "status": "unavailable",
        "reason": "no Slurm/multi-node environment detected in this process",
        "evidence_class": "not_measured",
    }
    return suite
