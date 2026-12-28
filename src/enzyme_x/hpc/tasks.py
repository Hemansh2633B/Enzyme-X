"""Task identity + artifact manifests (Sprint 4A/4C).

A *task* is one unit of HPC work with a deterministic identity derived
from its type, configuration and input checksums — never from worker
assignment, wall-clock time or host resources. Two runs with the same
identity are the same computation and may reuse each other's validated
outputs; different inputs/configurations can never collide.

Artifact manifests are the contract between distributed workers and the
central coordinator: workers write immutable outputs + a manifest with
SHA-256 checksums; the coordinator re-validates checksums before any
reuse or database ingestion. Workers never write to the shared database.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.manifest import _package_versions, canonical_sha256

TASK_TYPES = (
    "embedding",
    "structure_prediction",
    "structure_retrieval",
    "structural_features",
    "feature_generation",
    "training",
    "hyperparameter_trial",
    "evaluation",
    "benchmark",
    "generic_command",
)


class PermanentTaskError(Exception):
    """Failure that retrying will not fix (bad config, missing input)."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ResourceRequest:
    cpus: int = 1
    mem_mb: int = 4096
    gpus: int = 0
    gpu_mem_mb: int = 0
    walltime_minutes: int = 60

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    """One schedulable unit of work. ``command`` and ``callable`` are exclusive.

    ``env`` is the **complete** environment a command runs with (allowlisted
    keys only) and ``timeout_seconds`` bounds a single attempt. Neither is part
    of the task identity: identity is what defines the computation (type,
    config, input checksums, seed), while env/timeout describe how it is run
    and are recorded in the summary for the job record.
    """

    task_type: str
    config: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)  # name -> sha256 checksum
    resources: ResourceRequest = field(default_factory=ResourceRequest)
    seed: int | None = None
    workflow_id: str | None = None
    stage: str | None = None
    command: list[str] | None = None
    env: dict[str, str] | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.task_type not in TASK_TYPES:
            raise ValueError(f"unknown task_type {self.task_type!r}; expected one of {TASK_TYPES}")
        if self.command is not None and len(self.command) == 0:
            raise ValueError("command must be non-empty when given")

    def identity_payload(self) -> dict[str, Any]:
        """Fields that define the computation (excludes resources/worker)."""
        return {
            "task_type": self.task_type,
            "config": self.config,
            "inputs": dict(sorted(self.inputs.items())),
            "seed": self.seed,
        }

    def task_id(self) -> str:
        return canonical_sha256(self.identity_payload())

    def summary(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id(),
            "task_type": self.task_type,
            "config": self.config,
            "inputs": self.inputs,
            "seed": self.seed,
            "workflow_id": self.workflow_id,
            "stage": self.stage,
            "resources": self.resources.as_dict(),
            "command": self.command,
            "env_keys": sorted(self.env) if self.env else [],
            "timeout_seconds": self.timeout_seconds,
        }


def build_artifact_manifest(
    task: TaskSpec,
    *,
    artifacts: list[str | Path],
    status: str,
    runtime_seconds: float,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Manifest for one task's outputs with per-artifact SHA-256 checksums."""
    output_checksums: dict[str, str] = {}
    artifact_entries: list[dict[str, Any]] = []
    for artifact in artifacts:
        path = Path(artifact)
        checksum = sha256_file(path) if path.is_file() else None
        entry: dict[str, Any] = {"path": str(path), "sha256": checksum}
        if path.is_file():
            entry["bytes"] = path.stat().st_size
            output_checksums[path.name] = checksum or ""
        artifact_entries.append(entry)
    manifest = {
        "task_id": task.task_id(),
        "task_type": task.task_type,
        "stage": task.stage,
        "workflow_id": task.workflow_id,
        "config": task.config,
        "inputs": task.inputs,
        "seed": task.seed,
        "execution_status": status,
        "hardware": hardware if hardware is not None else discover_hardware(),
        "software_versions": _package_versions(),
        "artifacts": artifact_entries,
        "output_checksums": output_checksums,
        "runtime_seconds": round(float(runtime_seconds), 4),
    }
    manifest["manifest_sha256"] = canonical_sha256(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    )
    return manifest


def validate_manifest(
    manifest: dict[str, Any], *, base_dir: str | Path | None = None
) -> dict[str, Any]:
    """Recompute checksums; report validity honestly (never raises)."""
    problems: list[str] = []
    expected_seal = canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    if manifest.get("manifest_sha256") != expected_seal:
        problems.append("manifest_sha256 mismatch (manifest was altered after sealing)")
    valid_entries = 0
    checked = 0
    for entry in manifest.get("artifacts") or []:
        path = Path(entry.get("path", ""))
        if base_dir is not None and not path.is_absolute():
            path = Path(base_dir) / path
        checked += 1
        if not path.is_file():
            problems.append(f"missing artifact: {entry.get('path')}")
            continue
        actual = sha256_file(path)
        if actual != entry.get("sha256"):
            problems.append(f"checksum mismatch: {path}")
        else:
            valid_entries += 1
    return {
        "valid": not problems,
        "problems": problems,
        "artifacts_checked": checked,
        "artifacts_valid": valid_entries,
        "execution_status": manifest.get("execution_status"),
    }


def write_manifest_atomic(manifest: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(out)
    return out


def read_manifest(path: str | Path) -> dict[str, Any] | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    try:
        return json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
