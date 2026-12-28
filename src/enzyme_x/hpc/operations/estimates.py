"""Resource and storage estimates for registered workloads.

Everything here is an **estimate**, and every field says which kind:

* ``heuristic_estimate`` — derived from the workload's declared cost profile
  (items, residues, precision, batch size). It is a planning number.
* ``measured_history`` — the caller supplied a throughput measured on their own
  hardware (``history``), so the runtime derives from that rate.

The two are never blended silently. A workload that requires a GPU on a host with no
GPU visible reports ``runnable=false`` and ``gpu_available=false`` — it does not
quietly produce a CPU number. The estimate describes *one task on one GPU*: item-level
fan-out across GPUs is a scheduling decision made from several tasks, and splitting one
model across GPUs is not implemented.

Precision changes memory, not arithmetic guarantees: fp16 halves activation memory in
the estimate; it does not promise the kernel is numerically equivalent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.operations.workloads import (
    WORKLOAD_DEFINITION_VERSION,
    EstimateProfile,
    WorkloadDefinition,
    WorkloadKind,
    get_definition,
)
from enzyme_x.hpc.planning import plan_batches

MIB = 1024 * 1024
GIB = 1024 * MIB

PRECISION_MEMORY_FACTOR: dict[str, float] = {
    "fp32": 1.0,
    "fp16": 0.55,
    "bf16": 0.55,
    "int8": 0.32,
}
PARALLEL_UNITS_CAP = 8
DEFAULT_RESIDUE_BUDGET = 8192
MIN_WALLTIME_MINUTES = 5
MAX_WALLTIME_MINUTES = 24 * 60


class EstimateKind(StrEnum):
    HEURISTIC = "heuristic_estimate"
    MEASURED = "measured_history"


def _human_bytes(value: int | None) -> str | None:
    if value is None:
        return None
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return None


def _ceil_minutes(seconds: float) -> int:
    minutes = math.ceil(max(0.0, seconds) / 60.0)
    return max(MIN_WALLTIME_MINUTES, min(MAX_WALLTIME_MINUTES, minutes))


def _gpu_inventory(hardware: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [item for item in (hardware.get("gpus") or []) if isinstance(item, Mapping)]


def _gpu_memory_mb(gpus: list[Mapping[str, Any]]) -> int | None:
    values = [int(item.get("memory_mib") or item.get("memory_mb") or 0) for item in gpus]
    present = [value for value in values if value > 0]
    return max(present) if present else None


class StorageEstimate(NormalizedModel):
    """Artifact storage this workload is expected to write."""

    workload_key: str
    kind: str
    n_items: int
    estimate_kind: str
    bytes_estimate: int
    human: str | None = None
    per_item_bytes: int = 0
    includes: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    definition_version: str = WORKLOAD_DEFINITION_VERSION

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ResourceEstimate(NormalizedModel):
    """One workload's expected cost, with the basis made explicit."""

    workload_key: str
    kind: str
    n_items: int
    sequence_length: int | None = None
    precision: str = "fp32"
    batch_size: int = 8
    cpus: int = 1
    ram_mb: int = 1024
    gpus: int = 0
    vram_mb: int | None = None
    walltime_minutes: int = MIN_WALLTIME_MINUTES
    estimated_serial_seconds: float = 0.0
    parallel_units: int = 1
    storage: StorageEstimate | None = None
    estimate_kind: str = EstimateKind.HEURISTIC.value
    confidence: str = "low"
    gpu_required: bool = False
    gpu_available: bool = False
    runnable: bool = True
    batch_plan: dict[str, Any] | None = None
    hardware_summary: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    definition_version: str = WORKLOAD_DEFINITION_VERSION

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def as_resource_request(self) -> dict[str, int]:
        """The scheduler-facing request (what would actually be asked of the queue)."""
        return {
            "cpus": self.cpus,
            "mem_mb": self.ram_mb,
            "gpus": self.gpus,
            "gpu_mem_mb": int(self.vram_mb or 0),
            "walltime_minutes": self.walltime_minutes,
        }


def _profile_for(definition: WorkloadDefinition) -> EstimateProfile:
    return definition.estimate_profile


def _parallel_units(definition: WorkloadDefinition, gpus: int, cpus: int) -> int:
    if definition.kind in {WorkloadKind.EMBEDDINGS} and gpus:
        return max(1, min(gpus, PARALLEL_UNITS_CAP))
    if definition.kind in {WorkloadKind.STRUCTURE_PREDICTION, WorkloadKind.INTERACTION_MODELLING}:
        return 1  # one prediction per GPU invocation; no fan-out is implemented
    return max(1, min(cpus, PARALLEL_UNITS_CAP, 4))


def estimate_storage(
    workload: str,
    *,
    items: int = 1,
    sequence_length: int | None = None,
    precision: str = "fp32",
    history: Mapping[str, float] | None = None,
) -> StorageEstimate:
    """Expected artifact bytes for a workload (labelled heuristic)."""
    definition = get_definition(workload)
    profile = _profile_for(definition)
    n_items = max(1, int(items))
    resolved_precision = precision if precision in PRECISION_MEMORY_FACTOR else "fp32"
    total = profile.storage_base_bytes + profile.storage_bytes_per_item * n_items
    if definition.kind is WorkloadKind.EMBEDDINGS:
        # Embedding vectors dominate; precision scales the on-disk dtype.
        total = int(total * PRECISION_MEMORY_FACTOR[resolved_precision])
    assumptions = [
        f"{n_items} item(s) at the workload's declared per-item artifact size",
        f"precision {resolved_precision} (storage scales with the on-disk dtype)",
    ]
    if sequence_length:
        assumptions.append(
            f"sequence length {int(sequence_length)} assumed typical; structure-like outputs "
            "scale with length, embeddings do not"
        )
    return StorageEstimate(
        workload_key=definition.key,
        kind=definition.kind.value,
        n_items=n_items,
        estimate_kind=EstimateKind.MEASURED.value if history else EstimateKind.HEURISTIC.value,
        bytes_estimate=int(total),
        human=_human_bytes(int(total)),
        per_item_bytes=profile.storage_bytes_per_item,
        includes=list(definition.output_expectations),
        assumptions=assumptions,
    )


def estimate_resources(
    workload: str,
    *,
    items: int = 1,
    sequence_length: int | None = None,
    precision: str = "fp32",
    batch_size: int | None = None,
    hardware: Mapping[str, Any] | None = None,
    history: Mapping[str, float] | None = None,
    cpus: int | None = None,
) -> ResourceEstimate:
    """Estimate CPU/RAM/GPU/VRAM/storage/time for one registered workload.

    ``hardware`` is injectable so the estimate can be taken for a target host (and so
    tests can supply a fake GPU inventory) instead of this process's host.
    """
    definition = get_definition(workload)
    profile = _profile_for(definition)
    resolved_precision = precision if precision in PRECISION_MEMORY_FACTOR else "fp32"
    hw = dict(hardware) if hardware is not None else discover_hardware()
    gpus = _gpu_inventory(hw)
    gpu_count = len(gpus)
    gpu_total_mb = _gpu_memory_mb(gpus)
    cpu_available = int(
        cpus or (hw.get("cpu") or {}).get("affinity_count") or hw.get("cpu_count") or 1
    )
    requested_cpus = max(1, min(int(definition.default_resources.cpus), max(1, cpu_available)))
    requested_gpus = int(definition.default_resources.gpus)
    resolved_batch = max(1, int(batch_size or profile.default_batch_size))
    n_items = max(1, int(items))
    length = int(sequence_length) if sequence_length else 0
    total_residues = n_items * length

    assumptions: list[str] = [
        f"{n_items} item(s); sequence length {length or 'not supplied'}",
        f"precision {resolved_precision} scales memory, not numerical equivalence",
        "throughput comes from the workload's declared cost profile, not from a benchmark "
        "of your data",
    ]
    limitations: list[str] = [
        "an estimate is a planning number; the recorded runtime of a finished run is the authority",
    ]

    gpu_available = gpu_count > 0
    gpu_required = bool(definition.gpu_required)
    runnable = True
    if requested_gpus > 0 and not gpu_available:
        requested_gpus = 0
        limitations.append(
            "no GPU is visible to this deployment: the request is downgraded to CPU, and "
            "workloads that cannot run on CPU are reported as not runnable"
        )
    if (
        requested_gpus
        and gpu_total_mb is not None
        and gpu_total_mb < definition.default_resources.mem_mb // 2
    ):
        limitations.append(
            f"visible GPU memory ({gpu_total_mb} MiB) is far below the declared footprint "
            f"({definition.default_resources.mem_mb} MiB RAM)"
        )

    serial_seconds = (
        profile.base_seconds
        + profile.seconds_per_item * n_items
        + profile.seconds_per_residue * total_residues
    )
    if gpu_required and not gpu_available:
        serial_seconds = 0.0
        runnable = False
        assumptions.append("runtime cannot be estimated without the GPU this engine requires")
    parallel_units = _parallel_units(definition, requested_gpus, requested_cpus)
    walltime = _ceil_minutes(serial_seconds / max(1, parallel_units))

    ram_mb = int(
        profile.base_ram_mb
        + profile.ram_mb_per_item * n_items
        + profile.ram_mb_per_residue * total_residues
    )
    vram_mb: int | None = None
    if requested_gpus:
        vram_mb = int(
            (profile.base_ram_mb + profile.ram_mb_per_residue * total_residues)
            * PRECISION_MEMORY_FACTOR[resolved_precision]
        )
        vram_mb = max(vram_mb, profile.base_ram_mb // 2)

    estimate_kind = EstimateKind.HEURISTIC.value
    confidence = "low"
    rate_key = f"{definition.key}_seconds_per_item"
    if history and float(history.get(rate_key) or 0) > 0:
        serial_seconds = float(history[rate_key]) * n_items
        walltime = _ceil_minutes(serial_seconds / max(1, parallel_units))
        estimate_kind = EstimateKind.MEASURED.value
        confidence = "medium"
        assumptions.append(f"runtime from supplied history rate {rate_key}")

    batch_plan: dict[str, Any] | None = None
    if definition.kind is WorkloadKind.EMBEDDINGS and total_residues:
        lengths = [length] * n_items
        batches = plan_batches(
            lengths,
            max_residues_per_batch=DEFAULT_RESIDUE_BUDGET,
            max_batch_size=resolved_batch,
        )
        batch_plan = {
            "n_batches": len(batches),
            "mean_batch_items": round(n_items / max(1, len(batches)), 2),
            "basis": "declared batch size and per-item length",
        }

    storage = estimate_storage(
        workload,
        items=n_items,
        sequence_length=sequence_length,
        precision=resolved_precision,
        history=history,
    )
    hardware_summary = {
        "gpu_count": gpu_count,
        "gpu_memory_mb": gpu_total_mb,
        "cpu_count": hw.get("cpu_count"),
        "cpu_affinity": (hw.get("cpu") or {}).get("affinity_count"),
        "ram_bytes": (hw.get("memory") or {}).get("available_bytes") or hw.get("ram_bytes"),
        "scheduler_available": sorted(
            name for name, path in (hw.get("schedulers") or {}).items() if path
        ),
        "recommended_profile": hw.get("recommended_profile"),
        "gpu_source": "nvidia-smi" if gpu_available else "unavailable",
    }
    if not gpu_available:
        assumptions.append("no GPU inventory: GPU/VRAM figures are absent, not zero-valued guesses")

    return ResourceEstimate(
        workload_key=definition.key,
        kind=definition.kind.value,
        n_items=n_items,
        sequence_length=sequence_length,
        precision=resolved_precision,
        batch_size=resolved_batch,
        cpus=requested_cpus,
        ram_mb=ram_mb,
        gpus=requested_gpus,
        vram_mb=vram_mb,
        walltime_minutes=walltime,
        estimated_serial_seconds=round(serial_seconds, 3),
        parallel_units=parallel_units,
        storage=storage,
        estimate_kind=estimate_kind,
        confidence=confidence,
        gpu_required=gpu_required,
        gpu_available=gpu_available,
        runnable=runnable,
        batch_plan=batch_plan,
        hardware_summary=hardware_summary,
        assumptions=assumptions,
        limitations=limitations,
    )


__all__ = [
    "DEFAULT_RESIDUE_BUDGET",
    "GIB",
    "MIB",
    "PARALLEL_UNITS_CAP",
    "PRECISION_MEMORY_FACTOR",
    "EstimateKind",
    "ResourceEstimate",
    "StorageEstimate",
    "estimate_resources",
    "estimate_storage",
]
