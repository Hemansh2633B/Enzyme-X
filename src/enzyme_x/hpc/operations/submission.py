"""Turn a registered workload into the one ``TaskSpec`` the existing scheduler runs.

There are exactly two things an agent controls: *which* workload (a registered key) and
*which values* for its declared parameters. The command is then rendered by the fixed
builder in :mod:`enzyme_x.hpc.operations.workloads` — no shell strings, no interpolation,
no model-authored argv.

The task identity is ``task_type + params + input checksums + seed``. That is what makes
re-submitting the same science reuse the existing executor output instead of recomputing
it, and what makes a *changed* setting a visibly different task rather than a silent
re-run. Absolute paths, environment and timeouts are deliberately outside identity: they
describe how a run is executed, not what is computed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.operations.environment import (
    PreparedWorkDir,
    build_environment,
    prepare_work_dir,
    sha256_file,
)
from enzyme_x.hpc.operations.estimates import ResourceEstimate
from enzyme_x.hpc.operations.workloads import (
    WORKLOAD_DEFINITION_VERSION,
    ArtifactChecksumMismatch,
    UnsafeParameterError,
    WorkloadDefinition,
    validate_params,
)
from enzyme_x.hpc.tasks import ResourceRequest, TaskSpec

_SAFE_ARG = re.compile(r"^[A-Za-z0-9_.:+/@=, -]+$")
MIN_TIMEOUT_SECONDS = 60


def identity_config(definition: WorkloadDefinition, params: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a task's config that defines the computation."""
    return {
        "workload": definition.key,
        "definition_version": WORKLOAD_DEFINITION_VERSION,
        "params": dict(validate_params(definition, params)),
    }


def build_task_spec(
    definition: WorkloadDefinition,
    params: Mapping[str, Any],
    estimate: ResourceEstimate,
    *,
    input_checksums: Mapping[str, str] | None = None,
    workflow_id: str | None = None,
    seed: int | None = None,
) -> TaskSpec:
    """A TaskSpec without command/env — identity only, safe to hash."""
    resolved = validate_params(definition, params)
    request = estimate.as_resource_request()
    return TaskSpec(
        task_type=definition.task_type,
        config=identity_config(definition, resolved),
        inputs=dict(sorted((input_checksums or {}).items())),
        resources=ResourceRequest(
            cpus=int(request["cpus"]),
            mem_mb=int(request["mem_mb"]),
            gpus=int(request["gpus"]),
            gpu_mem_mb=int(request["gpu_mem_mb"]),
            walltime_minutes=int(request["walltime_minutes"]),
        ),
        seed=seed if seed is not None else _seed_from(resolved),
        workflow_id=workflow_id,
        stage=definition.kind.value,
        timeout_seconds=max(MIN_TIMEOUT_SECONDS, float(estimate.walltime_minutes) * 60.0),
    )


def _seed_from(params: Mapping[str, Any]) -> int | None:
    value = params.get("seed")
    return int(value) if isinstance(value, int) else None


class MaterialisedSubmission(NormalizedModel):
    """A ready-to-submit task: validated argv, isolated mounts, allowlisted env."""

    task_id: str
    workload_key: str
    command: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    substituted_params: dict[str, Any] = Field(default_factory=dict)
    work_dir: str
    env_keys: list[str] = Field(default_factory=list)
    withheld_env_keys: list[str] = Field(default_factory=list)
    inputs: list[dict[str, Any]] = Field(default_factory=list)
    timeout_seconds: float | None = None
    notes: list[str] = Field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def materialise(
    definition: WorkloadDefinition,
    task: TaskSpec,
    params: Mapping[str, Any],
    estimate: ResourceEstimate,
    *,
    work_root: Path | str,
    inputs: Mapping[str, Path | str] | None = None,
    input_checksums: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
    operator_allowlist: str | None = None,
) -> tuple[TaskSpec, MaterialisedSubmission]:
    """Mount inputs, build the environment, render the fixed command.

    Input parameters are declared by *name* (``"input": "records.jsonl"``); the
    materialised absolute path is substituted here, after validation, so an agent never
    chooses a path that the command will touch.
    """
    from enzyme_x.hpc.operations.workloads import build_command

    task_id = task.task_id()
    prepared: PreparedWorkDir = prepare_work_dir(
        Path(work_root),
        task_id,
        inputs=inputs,
        checksums=input_checksums,
    )
    resolved = validate_params(definition, params)
    mounted = {item.name: item for item in prepared.inputs}
    substituted: dict[str, Any] = {}
    for name, value in resolved.items():
        if isinstance(value, str) and value in mounted:
            path = mounted[value].path
            if not _SAFE_ARG.match(path):
                raise UnsafeParameterError(
                    f"materialised path for input {value!r} contains characters that are not "
                    f"permitted in a command argument: {path!r}. Choose a work root using "
                    "[A-Za-z0-9_.:+/@=, -] only."
                )
            substituted[name] = path
        else:
            substituted[name] = value
    if not mounted and definition.input_kinds not in (("none",), ()):
        prepared.notes.append(
            "this workload normally consumes an input artifact, but none was mounted: "
            f"declared input kinds are {', '.join(definition.input_kinds)}"
        )
    command = build_command(definition, substituted)
    env = build_environment(
        definition,
        prepared,
        environ=environ,
        operator_allowlist=operator_allowlist,
    )
    withheld = env.pop("ENZYME_X_HPC_WITHHELD", "")
    task.command = command
    task.env = env
    submission = MaterialisedSubmission(
        task_id=task_id,
        workload_key=definition.key,
        command=command,
        params=dict(resolved),
        substituted_params={k: str(v) for k, v in substituted.items()},
        work_dir=prepared.root,
        env_keys=sorted(env),
        withheld_env_keys=[item for item in withheld.split(",") if item],
        inputs=[item.model_dump(mode="json") for item in prepared.inputs],
        timeout_seconds=task.timeout_seconds,
        notes=[*prepared.notes, *estimate.limitations],
    )
    return task, submission


def checksum_of(path: Path | str) -> str:
    return sha256_file(Path(path))


def declared_input_checksums(paths: Mapping[str, Path | str] | None) -> dict[str, str]:
    """Hash whatever the caller actually supplied, so identity follows the bytes."""
    return {name: sha256_file(Path(path)) for name, path in (paths or {}).items()}


def merge_declared(supplied: Mapping[str, str], declared: Mapping[str, str]) -> dict[str, str]:
    """Combine hashes of supplied files with checksums the caller declared.

    A disagreement means the file on disk is not the file that was declared, which is a
    checksum mismatch and stops the submission — it is not a parameter problem to retry.
    """
    merged = dict(supplied)
    for name, checksum in declared.items():
        if name in merged and merged[name] != checksum:
            raise ArtifactChecksumMismatch(
                f"input {name!r} checksum mismatch: declared sha256 {checksum}, file is "
                f"{merged[name]}. Nothing was submitted."
            )
        merged[name] = checksum
    return merged


__all__ = [
    "MIN_TIMEOUT_SECONDS",
    "MaterialisedSubmission",
    "build_task_spec",
    "checksum_of",
    "declared_input_checksums",
    "identity_config",
    "materialise",
    "merge_declared",
]
