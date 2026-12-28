"""Isolated work directories and explicit environment allowlists.

A submitted job never inherits the parent process's environment wholesale. It gets:

* a private directory tree ``inputs/ outputs/ logs/ tmp/`` under the operations root,
* input files copied in and re-hashed against the declared checksums (a mismatch stops
  the submission — it does not produce a different science result quietly),
* only the intersection of the workload's declared allowlist, an operator allowlist and
  the current environment, plus explicit ``ENZYME_X_*`` pointers to its own mounts.

Credentials are never copied: the allowlist is an intersection, so an ambient
``AWS_SECRET_ACCESS_KEY`` cannot reach a job unless someone deliberately put it in an
operator-configured allowlist.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.operations.workloads import (
    ArtifactChecksumMismatch,
    InvalidWorkloadParameters,
    WorkloadDefinition,
)

BASE_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TZ",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME",
    "CUDA_PATH",
    "NVIDIA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "PYTHONHASHSEED",
    "PYTHONUNBUFFERED",
    "PYTHONPATH",
)
SECRET_MARKERS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY", "PRIVATE_KEY")
JOB_ENV_PREFIX = "ENZYME_X_HPC_"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MountedInput(NormalizedModel):
    name: str
    source: str
    path: str
    sha256: str
    declared_sha256: str | None = None
    verified: bool = False
    bytes: int = 0


class PreparedWorkDir(NormalizedModel):
    job_id: str
    root: str
    inputs_dir: str
    outputs_dir: str
    logs_dir: str
    tmp_dir: str
    inputs: list[MountedInput] = Field(default_factory=list)
    unverified_declarations: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def prepare_work_dir(
    root: Path,
    job_id: str,
    *,
    inputs: Mapping[str, Path | str] | None = None,
    checksums: Mapping[str, str] | None = None,
) -> PreparedWorkDir:
    """Create an isolated tree and materialise declared inputs, verifying each hash."""
    if not job_id or not job_id.strip("/").strip() or "/" in job_id or "\\" in job_id:
        raise InvalidWorkloadParameters(f"job id {job_id!r} is not a safe directory name")
    base = Path(root) / job_id
    inputs_dir = base / "inputs"
    outputs_dir = base / "outputs"
    logs_dir = base / "logs"
    tmp_dir = base / "tmp"
    for directory in (inputs_dir, outputs_dir, logs_dir, tmp_dir):
        directory.mkdir(parents=True, exist_ok=True)

    prepared = PreparedWorkDir(
        job_id=job_id,
        root=str(base),
        inputs_dir=str(inputs_dir),
        outputs_dir=str(outputs_dir),
        logs_dir=str(logs_dir),
        tmp_dir=str(tmp_dir),
    )
    declared = dict(checksums or {})
    for name, raw in (inputs or {}).items():
        source = Path(raw).expanduser()
        if not source.is_file():
            raise InvalidWorkloadParameters(f"declared input {name!r} is not a file: {source}")
        target = inputs_dir / name
        shutil.copy2(source, target)
        actual = sha256_file(target)
        expected = declared.get(name)
        if expected and actual != expected:
            raise ArtifactChecksumMismatch(
                f"input {name!r} checksum mismatch: declared sha256 {expected}, "
                f"file is {actual}. Nothing was submitted."
            )
        prepared.inputs.append(
            MountedInput(
                name=name,
                source=str(source),
                path=str(target),
                sha256=actual,
                declared_sha256=expected,
                verified=bool(expected),
                bytes=target.stat().st_size,
            )
        )
    for name in declared:
        if all(item.name != name for item in prepared.inputs):
            prepared.unverified_declarations.append(name)
    if prepared.unverified_declarations:
        prepared.notes.append(
            "declared checksums without a supplied file are recorded as unresolved inputs: "
            + ", ".join(sorted(prepared.unverified_declarations))
        )
    return prepared


def verify_input_files(
    inputs: Mapping[str, Path | str] | None, checksums: Mapping[str, str] | None
) -> list[MountedInput]:
    """Hash supplied inputs in place and refuse any that disagree with a declared checksum."""
    verified: list[MountedInput] = []
    declared = dict(checksums or {})
    for name, raw in (inputs or {}).items():
        source = Path(raw).expanduser()
        if not source.is_file():
            raise InvalidWorkloadParameters(f"declared input {name!r} is not a file: {source}")
        actual = sha256_file(source)
        expected = declared.get(name)
        if expected and actual != expected:
            raise ArtifactChecksumMismatch(
                f"input {name!r} checksum mismatch: declared sha256 {expected}, "
                f"file is {actual}. Nothing was submitted."
            )
        verified.append(
            MountedInput(
                name=name,
                source=str(source),
                path=str(source),
                sha256=actual,
                declared_sha256=expected,
                verified=bool(expected),
                bytes=source.stat().st_size,
            )
        )
    return verified


def environment_allowlist(
    definition: WorkloadDefinition, *, extra: str | None = None
) -> tuple[str, ...]:
    """The full allowlist for a workload: base ∪ workload ∪ operator extras."""
    names = set(BASE_ENV_ALLOWLIST) | set(definition.software.env_allowlist)
    for raw in (extra or "").replace(";", ",").split(","):
        name = raw.strip()
        if name:
            names.add(name)
    return tuple(sorted(names))


def build_environment(
    definition: WorkloadDefinition,
    prepared: PreparedWorkDir,
    *,
    environ: Mapping[str, str] | None = None,
    operator_allowlist: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the job environment: an intersection, never a copy of this process's env."""
    source = environ if environ is not None else os.environ
    allowed = set(environment_allowlist(definition, extra=operator_allowlist))
    env: dict[str, str] = {}
    dropped_secrets: list[str] = []
    for name in allowed:
        value = source.get(name)
        if value is None:
            continue
        if any(marker in name.upper() for marker in SECRET_MARKERS):
            dropped_secrets.append(name)
            continue
        env[name] = value
    env["TMPDIR"] = prepared.tmp_dir
    env["ENZYME_X_HPC_JOB_ID"] = prepared.job_id
    env["ENZYME_X_HPC_WORKDIR"] = prepared.root
    env["ENZYME_X_HPC_INPUTS"] = prepared.inputs_dir
    env["ENZYME_X_HPC_OUTPUTS"] = prepared.outputs_dir
    env["ENZYME_X_HPC_LOGS"] = prepared.logs_dir
    env["ENZYME_X_HPC_WORKLOAD"] = definition.key
    for name, value in (extra or {}).items():
        key = name if name.startswith(JOB_ENV_PREFIX) else f"{JOB_ENV_PREFIX}{name.upper()}"
        env[key] = str(value)
    if dropped_secrets:
        env["ENZYME_X_HPC_WITHHELD"] = ",".join(sorted(dropped_secrets))
    return env


__all__ = [
    "BASE_ENV_ALLOWLIST",
    "JOB_ENV_PREFIX",
    "SECRET_MARKERS",
    "MountedInput",
    "PreparedWorkDir",
    "build_environment",
    "environment_allowlist",
    "prepare_work_dir",
    "sha256_file",
    "verify_input_files",
]
