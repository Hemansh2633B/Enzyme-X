"""Hardware/scheduler discovery (Phase 7).

Everything is probed at runtime — no GPU model, core count, scheduler or
container runtime is ever hardcoded. Missing capabilities degrade to
empty/false findings so pipelines can fall back to CPU/local profiles.
"""

from __future__ import annotations

import csv
import io
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _ram_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def _gpus() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        completed = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version,memory.free,utilization.gpu,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    gpus: list[dict[str, Any]] = []
    for row in csv.reader(io.StringIO(completed.stdout)):
        if len(row) < 3:
            continue
        try:
            mem_mib = int(float(row[1].strip()))
        except ValueError:
            mem_mib = None

        def _int_or_none(fields: list[str], index: int) -> int | None:
            if len(fields) <= index:
                return None
            try:
                return int(float(fields[index].strip()))
            except ValueError:
                return None

        gpus.append(
            {
                "name": row[0].strip(),
                "memory_mib": mem_mib,
                "driver_version": row[2].strip(),
                "memory_free_mib": _int_or_none(row, 3),
                "utilization_gpu_pct": _int_or_none(row, 4),
                "compute_capability": row[5].strip() if len(row) > 5 and row[5].strip() else None,
            }
        )
    return gpus


def _cpu_model() -> str | None:
    """Best-effort CPU model string (labelled by source at call site)."""
    proc = Path("/proc/cpuinfo")
    try:
        if proc.exists():
            for line in proc.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[-1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _physical_cores(logical: int) -> int | None:
    """Physical core count from lscpu when available; never guessed."""
    exe = shutil.which("lscpu")
    if not exe:
        return None
    try:
        completed = subprocess.run(
            [exe, "--parsable"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        parts = line.split(":")
        if len(parts) >= 2 and "Core(s) per socket" in parts[0]:
            try:
                per_socket = int(parts[1])
            except ValueError:
                return None
            sockets = 1
            for other in completed.stdout.splitlines():
                op = other.split(":")
                if len(op) >= 2 and op[0].startswith("Socket(s)"):
                    try:
                        sockets = int(op[1])
                    except ValueError:
                        sockets = 1
            return per_socket * sockets
    return None


def _affinity_count() -> int | None:
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None


def _load_average() -> list[float] | None:
    try:
        return [round(v, 3) for v in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _available_ram_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def _cgroup_memory_limit() -> int | None:
    """Memory limit from cgroup v2/v1 when readable (containers/HPC)."""
    for candidate in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            if candidate.exists():
                raw = candidate.read_text(encoding="utf-8").strip()
                if raw and raw != "max":
                    value = int(raw)
                    return value if value < (1 << 62) else None
        except (OSError, ValueError):
            continue
    return None


def _cuda_runtime_version() -> str | None:
    exe = shutil.which("nvcc")
    if not exe:
        return None
    try:
        completed = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        if "release" in line:
            return line.strip()
    return None


def _slurm_environment() -> dict[str, Any]:
    keys = (
        "SLURM_JOB_ID",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_NUM_NODES",
        "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_NODE",
        "SLURM_GPUS_PER_NODE",
        "SLURM_JOB_GPUS",
        "SLURM_SUBMIT_DIR",
    )
    env = {k: os.environ.get(k) for k in keys if os.environ.get(k)}
    return {
        "in_slurm_job": bool(os.environ.get("SLURM_JOB_ID")),
        "job_env": env,
        "slurm_version": _slurm_version(),
    }


def _slurm_version() -> str | None:
    exe = shutil.which("sbatch") or shutil.which("slurmctld")
    if not exe:
        return None
    try:
        completed = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else None


def _recommended_profile(hw: dict[str, Any]) -> str:
    if hw.get("schedulers", {}).get("sbatch") and hw.get("cpu", {}).get("affinity_count"):
        return "slurm_multi_node_capable"
    if hw.get("gpus"):
        return "single_gpu" if len(hw["gpus"]) == 1 else "multi_gpu"
    return "cpu_local"


_UNSUPPORTED_GPU_QUERY = "memory.free,utilization.gpu,compute_cap"


def _which_map(names: tuple[str, ...]) -> dict[str, str | None]:
    return {name: shutil.which(name) for name in names}


def discover_hardware() -> dict[str, Any]:
    """Probe CPU/RAM/disk/GPU/schedulers/tools; never raises for missing kit.

    Extended in Sprint 4A with labelled sub-records (``cpu``, ``memory``,
    ``gpu_runtime``, ``slurm``, ``recommended_profile``). Top-level legacy
    keys are preserved for backward compatibility.
    """
    disk = shutil.disk_usage(os.getcwd())
    logical = os.cpu_count() or 0
    hardware: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_logical_count": logical,
        "ram_bytes": _ram_bytes(),
        "disk_free_bytes": int(disk.free),
        "disk_total_bytes": int(disk.total),
        "gpus": _gpus(),
        "schedulers": _which_map(("sbatch", "srun", "squeue", "qsub", "bsub")),
        "containers": _which_map(("apptainer", "singularity", "docker", "podman")),
        "tools": _which_map(
            (
                "mmseqs",
                "foldseek",
                "dssp",
                "mkdssp",
                "freesasa",
                "hmmsearch",
                "gmx",
                "run_openfold",
                "boltz",
            )
        ),
        "workflow_engines": _which_map(("snakemake", "nextflow")),
    }
    gpus = hardware["gpus"]
    physical = _physical_cores(logical)
    hardware["cpu"] = {
        "model": _cpu_model(),
        "architecture": platform.machine(),
        "logical_cores": logical,
        "physical_cores": physical,
        "physical_cores_source": "lscpu" if physical else "unavailable",
        "affinity_count": _affinity_count(),
        "load_average_1_5_15": _load_average(),
    }
    hardware["memory"] = {
        "total_bytes": hardware["ram_bytes"],
        "available_bytes": _available_ram_bytes(),
        "cgroup_limit_bytes": _cgroup_memory_limit(),
    }
    hardware["gpu_runtime"] = {
        "cuda_available_hint": bool(gpus),
        "cuda_runtime_version": _cuda_runtime_version(),
        "cuda_runtime_source": "nvcc --version" if _cuda_runtime_version() else "unavailable",
        "vendor_hint": "nvidia" if gpus else None,
    }
    hardware["slurm"] = _slurm_environment()
    hardware["recommended_profile"] = _recommended_profile(hardware)
    hardware["unsupported_requirements"] = (
        ["GPU: no nvidia-smi visible; GPU workloads will use CPU fallback"] if not gpus else []
    )
    return hardware


def resource_plan(hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    """Map workloads to preferred resources for the discovered hardware.

    Returns planning guidance only — actual allocation is decided by the
    scheduler/profile, and every workload keeps a CPU fallback.
    """
    hw = hardware or discover_hardware()
    has_gpu = bool(hw.get("gpus"))
    gpu_count = len(hw.get("gpus") or [])
    cpu = int(hw.get("cpu_count") or 1)
    plan = {
        "sequence_embedding_generation": {
            "preferred": "gpu" if has_gpu else "cpu",
            "devices": max(gpu_count, 0),
            "fallback": "cpu batched (slower, still correct)",
        },
        "sequence_clustering_mmseqs": {"preferred": "cpu_parallel", "cpus": cpu},
        "structure_search_foldseek": {"preferred": "cpu_parallel", "cpus": cpu},
        "structure_prediction": {
            "preferred": "gpu" if has_gpu else "unavailable-fast-path",
            "devices": max(gpu_count, 0),
            "fallback": "retrieve existing experimental/computed structures first",
        },
        "tree_regression": {"preferred": "cpu_parallel", "cpus": cpu},
        "neural_regression": {
            "preferred": "gpu" if has_gpu else "cpu",
            "fallback": "cpu (small datasets rarely benefit from GPU)",
        },
        "hyperparameter_search": {
            "preferred": "bounded_cpu",
            "note": "parallelism orchestrated per-trial; no nested oversubscription",
        },
        "structural_descriptors": {"preferred": "cpu_parallel", "cpus": cpu},
    }
    return {
        "hardware_summary": {
            "cpu_count": hw.get("cpu_count"),
            "ram_bytes": hw.get("ram_bytes"),
            "gpu_count": gpu_count,
            "schedulers_available": [k for k, v in (hw.get("schedulers") or {}).items() if v],
            "containers_available": [k for k, v in (hw.get("containers") or {}).items() if v],
        },
        "workloads": plan,
    }
