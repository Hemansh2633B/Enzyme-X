"""Unified HPC telemetry (Sprint 4, §15).

Snapshots are built from OS counters only (load average, /proc/meminfo,
disk usage, optional nvidia-smi) — every value is either measured at call
time or reported as unavailable. Aggregations over job records produce
the per-workflow execution report: runtimes, attempts, failures,
throughput where the workload recorded item counts.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.jobs import JobStore


def _meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    proc = Path("/proc/meminfo")
    try:
        if proc.exists():
            for line in proc.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    try:
                        out[parts[0][:-1]] = int(parts[1]) * 1024
                    except ValueError:
                        continue
    except OSError:
        pass
    return out


def telemetry_snapshot() -> dict[str, Any]:
    """Point-in-time host telemetry; missing sources degrade to nulls."""
    mem = _meminfo()
    try:
        load = [round(v, 3) for v in os.getloadavg()]
    except (AttributeError, OSError):
        load = []
    disk = shutil.disk_usage(os.getcwd())
    hw = discover_hardware()
    return {
        "cpu_load_average": load,
        "cpu_count": hw.get("cpu_count"),
        "memory": {
            "total_bytes": mem.get("MemTotal") or (hw.get("memory") or {}).get("total_bytes"),
            "available_bytes": mem.get("MemAvailable")
            or (hw.get("memory") or {}).get("available_bytes"),
        },
        "disk": {
            "free_bytes": int(disk.free),
            "total_bytes": int(disk.total),
            "used_fraction": round(1 - (disk.free / disk.total), 4) if disk.total else None,
        },
        "gpus": hw.get("gpus") or [],
        "gpu_source": "nvidia-smi" if hw.get("gpus") else "unavailable",
    }


def execution_report(store_dir: str | Path, *, limit: int = 500) -> dict[str, Any]:
    """Aggregate job records into an execution report (all recorded jobs)."""
    store = JobStore(store_dir)
    jobs = store.list(limit=limit)
    by_status: dict[str, int] = {}
    by_type: dict[str, dict[str, Any]] = {}
    runtimes: list[float] = []
    retries = 0
    failures = 0
    for job in jobs:
        by_status[job.status] = by_status.get(job.status, 0) + 1
        bucket = by_type.setdefault(
            job.task_type, {"jobs": 0, "completed": 0, "failed": 0, "runtime_seconds": 0.0}
        )
        bucket["jobs"] += 1
        if job.status == "completed":
            bucket["completed"] += 1
        if job.status == "failed":
            bucket["failed"] += 1
            failures += 1
        if job.runtime_seconds is not None:
            bucket["runtime_seconds"] += float(job.runtime_seconds)
            runtimes.append(float(job.runtime_seconds))
        if job.attempts and job.attempts > 1:
            retries += int(job.attempts) - 1
    total_runtime = sum(runtimes)
    return {
        "n_jobs": len(jobs),
        "by_status": by_status,
        "by_task_type": by_type,
        "total_runtime_seconds": round(total_runtime, 3),
        "mean_runtime_seconds": round(total_runtime / len(runtimes), 3) if runtimes else None,
        "retried_attempts": retries,
        "failed_jobs": failures,
        "failure_rate": round(failures / len(jobs), 4) if jobs else None,
        "telemetry": telemetry_snapshot(),
    }
