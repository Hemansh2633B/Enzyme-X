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
                "--query-gpu=name,memory.total,driver_version",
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
        gpus.append(
            {
                "name": row[0].strip(),
                "memory_mib": mem_mib,
                "driver_version": row[2].strip(),
            }
        )
    return gpus


def _which_map(names: tuple[str, ...]) -> dict[str, str | None]:
    return {name: shutil.which(name) for name in names}


def discover_hardware() -> dict[str, Any]:
    """Probe CPU/RAM/disk/GPU/schedulers/tools; never raises for missing kit."""
    disk = shutil.disk_usage(os.getcwd())
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_logical_count": os.cpu_count() or 0,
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
