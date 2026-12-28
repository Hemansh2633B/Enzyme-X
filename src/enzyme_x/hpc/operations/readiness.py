"""What this deployment can actually run right now.

Readiness is observed, not declared: schedulers come from binaries on ``PATH``, GPUs from
``nvidia-smi``, software from ``which``/``importlib``. A missing GPU therefore shows up as
an absent GPU inventory and a non-runnable GPU workload — never as a zero-memory GPU, a
"cloud fallback" or a fabrication. Readiness is safe for agents to call freely: it touches
no scheduler queue state and submits nothing.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from importlib import util as importlib_util
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.operations.workloads import (
    DEFINITIONS,
    WORKLOAD_DEFINITION_VERSION,
    WorkloadDefinition,
    declared_checks,
)

SCHEDULER_BINARIES: dict[str, tuple[str, ...]] = {
    "local": (),
    "slurm": ("sbatch", "squeue"),
}
OPTIONAL_BINARIES: dict[str, tuple[str, ...]] = {"slurm": ("sacct", "scancel")}


def _binary_paths(names: tuple[str, ...]) -> dict[str, str | None]:
    return {name: shutil.which(name) for name in names}


def inspect_hardware(*, probe: bool = True) -> dict[str, Any]:
    """Normalised hardware inventory, with the source of every number recorded."""
    if not probe:
        return {
            "probing": False,
            "cpu_count": None,
            "gpus": [],
            "gpu_count": 0,
            "memory": None,
            "schedulers": dict.fromkeys(SCHEDULER_BINARIES, False),
            "recommended_profile": None,
            "limitations": ["hardware probing was disabled; no CPU, memory or GPU figures exist"],
        }
    raw = discover_hardware()
    gpus = list(raw.get("gpus") or [])
    memory = raw.get("memory") or {}
    schedulers = {
        name: bool(all(shutil.which(bin_) for bin_ in bins)) if bins else True
        for name, bins in SCHEDULER_BINARIES.items()
    }
    limitations: list[str] = []
    if not gpus:
        limitations.append(
            "no GPU is visible to this deployment (nvidia-smi absent or reported nothing); "
            "GPU memory and utilisation metrics are unavailable rather than zero"
        )
    gpu_memory = [int(gpu.get("memory_mib") or 0) for gpu in gpus if gpu.get("memory_mib")]
    payload: dict[str, Any] = {
        "probing": True,
        "cpu_count": raw.get("cpu_count"),
        "cpu_affinity": (raw.get("cpu") or {}).get("affinity_count"),
        "cpu_model": (raw.get("cpu") or {}).get("model"),
        "memory": {
            "total_bytes": memory.get("total_bytes") or raw.get("ram_bytes"),
            "available_bytes": memory.get("available_bytes"),
        },
        "gpus": gpus,
        "gpu_count": len(gpus),
        "gpu_memory_mib": max(gpu_memory) if gpu_memory else None,
        "gpus_multi": len(gpus) > 1,
        "multi_gpu_supported": False,
        "schedulers": schedulers,
        "scheduler_binaries": {
            name: _binary_paths(bins) for name, bins in SCHEDULER_BINARIES.items() if bins
        },
        "optional_binaries": {
            name: _binary_paths(bins) for name, bins in OPTIONAL_BINARIES.items()
        },
        "recommended_profile": raw.get("recommended_profile"),
        "source": {
            "cpu": "psutil/os",
            "gpu": "nvidia-smi" if gpus else "unavailable",
            "schedulers": "PATH",
        },
        "limitations": limitations,
    }
    payload["notes"] = (
        [
            "several GPUs are visible: each submitted task uses one of them, so using more "
            "than one means submitting one task per GPU. Splitting a model across GPUs "
            "(tensor/pipeline parallelism) and distributed training are not implemented."
        ]
        if len(gpus) > 1
        else []
    )
    return payload


class ToolAvailability(NormalizedModel):
    workload_key: str
    title: str
    kind: str
    ready: bool
    missing: list[str] = Field(default_factory=list)
    software: dict[str, Any] = Field(default_factory=dict)
    gpu_required: bool = False
    gpu_available: bool = False
    runnable: bool = True
    supports_checkpoint: bool = False
    evidence_class: str = "computational"
    scheduler_hint: str = "local"
    notes: list[str] = Field(default_factory=list)


def _availability(
    definition: WorkloadDefinition, *, gpu_count: int, slurm: bool
) -> ToolAvailability:
    checks = declared_checks(
        definition, {name: shutil.which(name) for name in definition.software.executables}
    )
    for package in definition.software.python_packages:
        checks["python_packages"][package] = (
            importlib_util.find_spec(package.replace("-", "_")) is not None
        )
    missing = sorted(
        [name for name, ok in checks["executables"].items() if not ok]
        + [name for name, ok in checks["python_packages"].items() if not ok]
    )
    gpu_ok = gpu_count > 0 or not definition.gpu_required
    notes: list[str] = []
    if definition.gpu_required and gpu_count == 0:
        notes.append("requires a GPU; none is visible, so this workload is not runnable here")
    if definition.multi_gpu:
        notes.append("declares multi-GPU support")
    return ToolAvailability(
        workload_key=definition.key,
        title=definition.title,
        kind=definition.kind.value,
        ready=not missing,
        missing=missing,
        software={
            "executables": checks["executables"],
            "python_packages": checks["python_packages"],
            "env_allowlist": list(definition.software.env_allowlist),
            "notes": definition.software.notes,
        },
        gpu_required=definition.gpu_required,
        gpu_available=gpu_count > 0,
        runnable=bool(gpu_ok and not missing),
        supports_checkpoint=definition.supports_checkpoint,
        evidence_class=definition.evidence_class,
        scheduler_hint="slurm" if slurm else "local",
        notes=notes,
    )


class ReadinessReport(NormalizedModel):
    ready: bool
    checked_at: str
    definition_version: str = WORKLOAD_DEFINITION_VERSION
    hardware: dict[str, Any] = Field(default_factory=dict)
    schedulers: dict[str, bool] = Field(default_factory=dict)
    default_scheduler: str = "local"
    gpu: dict[str, Any] = Field(default_factory=dict)
    workloads: list[ToolAvailability] = Field(default_factory=list)
    ready_workloads: list[str] = Field(default_factory=list)
    blocked_workloads: list[str] = Field(default_factory=list)
    blocking: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def inspect_readiness(*, hardware: dict[str, Any] | None = None) -> ReadinessReport:
    """Can this deployment run registered workloads, and with which scheduler?"""
    hw = hardware if hardware is not None else inspect_hardware()
    gpu_count = int(hw.get("gpu_count") or 0)
    schedulers = dict(hw.get("schedulers") or {})
    slurm = bool(schedulers.get("slurm"))
    default_scheduler = "slurm" if slurm else "local"
    reports = [_availability(item, gpu_count=gpu_count, slurm=slurm) for item in DEFINITIONS]
    ready = [item.workload_key for item in reports if item.runnable]
    blocked = [item.workload_key for item in reports if not item.runnable]
    blocking: list[str] = []
    if not ready:
        blocking.append("no registered workload can run on this deployment as configured")
    warnings = list(hw.get("limitations") or []) + list(hw.get("notes") or [])
    if not slurm:
        warnings.append(
            "sbatch/squeue were not found: submissions use the in-process local scheduler, "
            "which cannot survive this process"
        )
    warnings.append(
        "readiness is a snapshot: a queue or node can change between this call and submission"
    )
    return ReadinessReport(
        ready=bool(ready),
        checked_at=datetime.now(UTC).isoformat(),
        hardware=hw,
        schedulers={name: bool(ok) for name, ok in schedulers.items()},
        default_scheduler=default_scheduler,
        gpu={
            "count": gpu_count,
            "memory_mib": hw.get("gpu_memory_mib"),
            "source": (hw.get("source") or {}).get("gpu"),
            "multi_gpu_supported": False,
        },
        workloads=reports,
        ready_workloads=ready,
        blocked_workloads=blocked,
        blocking=blocking,
        warnings=warnings,
    )


def inspect_available_tools(*, hardware: dict[str, Any] | None = None) -> list[ToolAvailability]:
    """Per-workload software availability, without any readiness verdict."""
    hw = hardware if hardware is not None else inspect_hardware()
    gpu_count = int(hw.get("gpu_count") or 0)
    slurm = bool((hw.get("schedulers") or {}).get("slurm"))
    return [_availability(item, gpu_count=gpu_count, slurm=slurm) for item in DEFINITIONS]


__all__ = [
    "OPTIONAL_BINARIES",
    "SCHEDULER_BINARIES",
    "ReadinessReport",
    "ToolAvailability",
    "inspect_available_tools",
    "inspect_hardware",
    "inspect_readiness",
]
