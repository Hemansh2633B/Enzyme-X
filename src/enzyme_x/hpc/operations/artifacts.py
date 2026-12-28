"""Artifacts, checksums and reproducibility records for finished jobs.

A job's artifacts are whatever the executor's manifest lists — paths, sha256, bytes — so
retrieval is a lookup plus an optional copy, never a directory listing an agent can aim
elsewhere. Verification re-hashes the file on disk and compares it with both the manifest
and any checksum the caller supplies; a mismatch is a typed failure, not a warning.

The reproducibility manifest is the JSON a supervisor can archive next to a paper: what ran,
with which parameters, on which inputs (by checksum), under which resource request, against
which software versions, and which numbers were estimates rather than measurements.
Paths back into the job's own work directory are rewritten as ``<input:name>`` /
``<output:name>`` placeholders so the record stays portable.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.jobs import JobRecord
from enzyme_x.hpc.operations.environment import sha256_file
from enzyme_x.hpc.operations.estimates import ResourceEstimate
from enzyme_x.hpc.operations.workloads import (
    WORKLOAD_DEFINITION_VERSION,
    ArtifactChecksumMismatch,
    ArtifactNotFound,
    WorkloadDefinition,
)

REPRODUCIBILITY_SCHEMA = "enzyme_x.hpc.reproducibility/1"
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024


class ArtifactRecord(NormalizedModel):
    name: str
    path: str
    sha256: str | None = None
    bytes: int | None = None
    source: str = "manifest"
    verified: bool = False
    copied_to: str | None = None

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ChecksumVerification(NormalizedModel):
    name: str
    path: str
    recorded_sha256: str | None = None
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    match: bool = False
    bytes: int | None = None
    checked_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    notes: list[str] = Field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _work_dir(record: JobRecord, work_root: Path | str | None) -> Path:
    if record.work_dir:
        return Path(record.work_dir)
    if work_root is None:
        raise ArtifactNotFound(
            f"job {record.job_id} has no recorded work directory; pass work_root explicitly"
        )
    return Path(work_root) / record.task_id


def _manifest_path(record: JobRecord, work_dir: Path) -> Path | None:
    if record.manifest_path and Path(record.manifest_path).is_file():
        return Path(record.manifest_path)
    candidate = work_dir / "manifest.json"
    return candidate if candidate.is_file() else None


def read_manifest(record: JobRecord, *, work_root: Path | str | None = None) -> dict[str, Any]:
    work_dir = _work_dir(record, work_root)
    path = _manifest_path(record, work_dir)
    if path is None:
        raise ArtifactNotFound(
            f"job {record.job_id} ({record.status}) has no artifact manifest under {work_dir}: "
            "nothing was produced to retrieve"
        )
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactNotFound(f"manifest for {record.job_id} is unreadable: {exc}") from exc


def _safe_name(name: str) -> str:
    candidate = name.strip()
    if not candidate or "/" in candidate or "\\" in candidate or candidate.startswith("."):
        raise ArtifactNotFound(
            f"artifact name {name!r} is not a plain file name inside the job's output directory"
        )
    return candidate


def list_artifacts(
    record: JobRecord, *, work_root: Path | str | None = None
) -> list[ArtifactRecord]:
    """Every artifact the manifest records, verified against the file on disk."""
    manifest = read_manifest(record, work_root=work_root)
    entries: list[ArtifactRecord] = []
    for item in manifest.get("artifacts") or []:
        path = Path(str(item.get("path") or ""))
        entry = ArtifactRecord(
            name=path.name or str(item.get("name") or "artifact"),
            path=str(path),
            sha256=item.get("sha256"),
            bytes=item.get("bytes"),
            source="manifest",
        )
        if path.is_file():
            entry.verified = bool(entry.sha256) and sha256_file(path) == entry.sha256
        entries.append(entry)
    if not entries:
        outputs = _work_dir(record, work_root) / "outputs"
        if outputs.is_dir():
            for path in sorted(p for p in outputs.iterdir() if p.is_file()):
                entries.append(
                    ArtifactRecord(
                        name=path.name,
                        path=str(path),
                        sha256=sha256_file(path),
                        bytes=path.stat().st_size,
                        source="output_dir",
                    )
                )
    return entries


def retrieve_artifact(
    record: JobRecord,
    name: str,
    *,
    work_root: Path | str | None = None,
    destination: Path | str | None = None,
    verify: bool = True,
) -> ArtifactRecord:
    """Locate one artifact (optionally copying it out) without leaving the job directory."""
    safe = _safe_name(name)
    artifacts = list_artifacts(record, work_root=work_root)
    chosen = next((item for item in artifacts if item.name == safe), None)
    if chosen is None:
        known = ", ".join(item.name for item in artifacts) or "none"
        raise ArtifactNotFound(
            f"job {record.job_id} has no artifact {safe!r}; recorded artifacts: {known}"
        )
    if not Path(chosen.path).is_file():
        raise ArtifactNotFound(
            f"artifact {safe!r} is recorded for job {record.job_id} but the file is gone: "
            f"{chosen.path}"
        )
    if verify:
        verification = verify_artifact(record, safe, work_root=work_root)
        if not verification.match:
            raise ArtifactChecksumMismatch(
                f"artifact {safe!r} does not match its recorded sha256 "
                f"({verification.recorded_sha256} != {verification.actual_sha256}); "
                "the file was modified or corrupted after the run"
            )
    if destination is not None:
        target = Path(destination)
        if target.is_dir():
            target = target / safe
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chosen.path, target)
        chosen.copied_to = str(target)
    return chosen


def verify_artifact(
    record: JobRecord,
    name: str,
    *,
    work_root: Path | str | None = None,
    expected_sha256: str | None = None,
) -> ChecksumVerification:
    """Re-hash one artifact and compare with the manifest (and any expected checksum)."""
    safe = _safe_name(name)
    work_dir = _work_dir(record, work_root)
    artifacts = {item.name: item for item in list_artifacts(record, work_root=work_root)}
    entry = artifacts.get(safe)
    if entry is None:
        raise ArtifactNotFound(
            f"job {record.job_id} has no artifact {safe!r}; known: " + ", ".join(sorted(artifacts))
        )
    path = Path(entry.path)
    verification = ChecksumVerification(
        name=safe,
        path=str(path),
        recorded_sha256=entry.sha256,
        expected_sha256=expected_sha256,
    )
    if not path.is_file():
        verification.notes.append(f"file missing: {path}")
        return verification
    actual = sha256_file(path)
    verification.actual_sha256 = actual
    verification.bytes = path.stat().st_size
    ok_manifest = (entry.sha256 or actual) == actual
    ok_expected = (expected_sha256 or actual) == actual
    verification.match = bool(ok_manifest and ok_expected)
    if not ok_manifest:
        verification.notes.append(
            "file no longer matches the checksum recorded at completion; treat this output as "
            "untrusted and re-run rather than reusing it"
        )
    if not ok_expected:
        verification.notes.append("file does not match the checksum supplied by the caller")
    if verification.bytes and verification.bytes > MAX_ARTIFACT_BYTES:
        verification.notes.append(
            f"artifact is larger than the {MAX_ARTIFACT_BYTES // (1024 * 1024)} MiB inline limit; "
            "copy it in place rather than passing its contents to a model"
        )
    if not path.is_relative_to(work_dir):
        verification.notes.append(
            "artifact path lies outside the recorded work directory; the manifest may be stale"
        )
    return verification


def _placeholder_paths(
    value: Any, inputs: Iterable[tuple[str, str]], outputs: Iterable[tuple[str, str]]
) -> Any:
    if isinstance(value, str):
        for name, path in outputs:
            if path and value == path:
                return f"<output:{name}>"
        for name, path in inputs:
            if path and value == path:
                return f"<input:{name}>"
        return value
    if isinstance(value, dict):
        return {k: _placeholder_paths(v, inputs, outputs) for k, v in value.items()}
    if isinstance(value, list):
        return [_placeholder_paths(item, inputs, outputs) for item in value]
    return value


def reproducibility_manifest(
    record: JobRecord,
    definition: WorkloadDefinition,
    *,
    estimate: ResourceEstimate | None = None,
    params: Mapping[str, Any] | None = None,
    command: list[str] | None = None,
    work_root: Path | str | None = None,
    hardware: Mapping[str, Any] | None = None,
    inputs: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The archival record of one run: inputs by checksum, parameters, resources, versions."""
    try:
        artifacts = list_artifacts(record, work_root=work_root)
        artifact_payload = [item.describe() for item in artifacts]
        manifest_note: str | None = None
    except ArtifactNotFound as exc:
        artifact_payload = []
        manifest_note = str(exc)
    input_pairs = [(name, path) for name, path in (inputs or {}).items()]
    output_pairs = [(item.name, item.path) for item in artifacts]
    payload: dict[str, Any] = {
        "schema": REPRODUCIBILITY_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "job": {
            "job_id": record.job_id,
            "scheduler": record.scheduler,
            "scheduler_job_id": record.scheduler_job_id,
            "status": record.status,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "ended_at": record.ended_at,
            "runtime_seconds": record.runtime_seconds,
            "attempts": record.attempts,
            "session_id": record.session_id,
            "workflow_id": record.workflow_id,
            "work_dir": record.work_dir,
            "resumed_from": record.resumed_from,
            "checkpoint_supported": record.checkpoint_supported,
        },
        "workload": {
            "key": definition.key,
            "kind": definition.kind.value,
            "title": definition.title,
            "version": WORKLOAD_DEFINITION_VERSION,
            "evidence_class": definition.evidence_class,
            "task_type": definition.task_type,
            "supports_checkpoint": definition.supports_checkpoint,
            "multi_gpu": False,
            "gpus_per_task": 1,
            "item_fan_out": "separate per-GPU tasks, planned outside this record",
            "software_environment": {
                "executables": list(definition.software.executables),
                "python_packages": list(definition.software.python_packages),
            },
        },
        "parameters": _placeholder_paths(dict(params or {}), input_pairs, output_pairs),
        "command_template": list(command or (record.task_summary or {}).get("command") or []),
        "task": {
            "task_id": record.task_id,
            "identity": (record.task_summary or {}).get("config"),
            "input_checksums": dict(sorted((inputs or {}).items()))
            if inputs
            else (record.task_summary or {}).get("inputs"),
        },
        "resources": {
            "requested": record.resource_request or (record.task_summary or {}).get("resources"),
            "used": record.resource_usage
            or {"source": "unavailable", "note": "the scheduler reported no usage for this job"},
            "timeout_seconds": record.timeout_seconds,
        },
        "software_versions": record.software_versions
        or {"source": "unavailable", "note": "no versions were recorded for this run"},
        "approval": record.approval,
        "artifacts": artifact_payload,
        "environment": {
            "env_keys": (record.task_summary or {}).get("env_keys") or [],
            "note": "values are not recorded; only the allowlisted key names",
        },
        "hardware": dict(hardware or {}) or None,
        "estimate": (
            {
                "kind": estimate.estimate_kind,
                "walltime_minutes": estimate.walltime_minutes,
                "cpus": estimate.cpus,
                "ram_mb": estimate.ram_mb,
                "gpus": estimate.gpus,
                "vram_mb": estimate.vram_mb,
                "storage_bytes": estimate.storage.bytes_estimate if estimate.storage else None,
                "assumptions": list(estimate.assumptions),
                "limitations": list(estimate.limitations),
            }
            if estimate
            else None
        ),
        "honesty": {
            "estimates_are_estimates": bool(estimate),
            "measured_usage": bool(record.resource_usage),
            "notes": [
                "an estimate is a plan; the recorded runtime and usage are the evidence",
                "one task uses one GPU at most; model-splitting across GPUs and distributed "
                "training are not implemented",
            ],
        },
        "limitations": [*definition.limitations, *([manifest_note] if manifest_note else [])],
    }
    return payload


def write_reproducibility_manifest(payload: Mapping[str, Any], destination: Path | str) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True), encoding="utf-8")
    return path


__all__ = [
    "MAX_ARTIFACT_BYTES",
    "REPRODUCIBILITY_SCHEMA",
    "ArtifactRecord",
    "ChecksumVerification",
    "list_artifacts",
    "read_manifest",
    "reproducibility_manifest",
    "retrieve_artifact",
    "verify_artifact",
    "write_reproducibility_manifest",
]
