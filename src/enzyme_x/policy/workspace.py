"""The workspace sandbox and the registered-runner allowlist.

Two rules, enforced in code:

* **Files** — an agent may read and write only inside its session workspace. Absolute
  paths, ``..`` segments, symlinks pointing outside, ``.git`` and credential-shaped names are
  refused, and the resolved path is what the caller gets, so a check cannot be handed a path
  it will later follow somewhere else.
* **Commands** — there is no unrestricted shell. A scientific command names a *registered
  runner*, whose argv is fixed except for validated parameters. An unknown runner is a denial,
  and so is a parameter that would let the caller choose the executable, a flag or a path.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from enzyme_x.core.security import confined_path
from enzyme_x.policy.semantics import ReasonCode, WorkspaceViolation

_PROTECTED_NAMES = frozenset(
    {
        ".git",
        ".ssh",
        ".aws",
        ".netrc",
        ".env",
        "id_rsa",
        "id_ed25519",
        "credentials",
        "credentials.json",
        "secrets.yaml",
        "secrets.yml",
    }
)
_CREDENTIAL_SHAPE = re.compile(r"(?i)(secret|token|credential|password|api[_-]?key|\.pem$|\.key$)")
_PARAM_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_SAFE_PARAM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._:/@+-]{0,200}$")


@dataclass(frozen=True)
class WorkspaceSandbox:
    """A session workspace with an explicit, narrow write surface."""

    root: Path
    writable: tuple[str, ...] = ("artifacts", "reports", "dossiers", "notes")
    max_bytes: int = 200 * 1024 * 1024

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).resolve())

    # -- path handling ----------------------------------------------------
    def resolve(self, relative: str | Path, *, mode: str = "read") -> Path:
        """Resolve ``relative`` inside the workspace or raise :class:`WorkspaceViolation`."""

        text = str(relative)
        if not text.strip():
            raise WorkspaceViolation(
                "an empty path is not a workspace path",
                reason=ReasonCode.WORKSPACE_ESCAPE,
                action="artifact.write",
            )
        candidate = Path(text)
        if candidate.is_absolute():
            raise WorkspaceViolation(
                f"absolute paths are not allowed: {text!r}",
                reason=ReasonCode.WORKSPACE_ESCAPE,
                action="artifact.write",
                details={"path": text},
            )
        parts = [part for part in candidate.parts if part not in {"", "."}]
        if any(part == ".." for part in parts):
            raise WorkspaceViolation(
                f"path traversal is not allowed: {text!r}",
                reason=ReasonCode.WORKSPACE_ESCAPE,
                action="artifact.write",
                details={"path": text},
            )
        if any(part in _PROTECTED_NAMES or _CREDENTIAL_SHAPE.search(part) for part in parts):
            raise WorkspaceViolation(
                f"path component is protected: {text!r}",
                reason=ReasonCode.WORKSPACE_ESCAPE,
                action="artifact.write",
                details={"path": text},
            )
        try:
            resolved = confined_path(self.root, Path(*parts))
        except Exception as exc:  # DataValidationError from the shared guard
            raise WorkspaceViolation(
                f"path escapes the session workspace: {text!r}",
                reason=ReasonCode.WORKSPACE_ESCAPE,
                action="artifact.write",
                details={"path": text, "error": str(exc)},
            ) from exc
        if resolved == self.root:
            raise WorkspaceViolation(
                "the workspace root is not a file path",
                reason=ReasonCode.WORKSPACE_ESCAPE,
                action="artifact.write",
            )
        if mode == "write":
            self._require_writable(resolved, parts)
        return resolved

    def _require_writable(self, resolved: Path, parts: list[str]) -> None:
        if not self.writable:
            raise WorkspaceViolation(
                "this workspace is read-only",
                reason=ReasonCode.CAPABILITY_DENIED,
                action="artifact.write",
            )
        top = parts[0] if len(parts) > 1 else ""
        if top not in self.writable:
            raise WorkspaceViolation(
                f"only {sorted(self.writable)} may be written inside the workspace",
                reason=ReasonCode.CAPABILITY_DENIED,
                action="artifact.write",
                details={"path": str(resolved), "writable": list(self.writable)},
            )

    # -- artifact API -----------------------------------------------------
    def write_text(self, relative: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
        path = self.resolve(relative, mode="write")
        data = text.encode(encoding)
        if len(data) > self.max_bytes:
            raise WorkspaceViolation(
                f"artifact would exceed the workspace byte budget ({self.max_bytes})",
                reason=ReasonCode.QUOTA_EXCEEDED,
                action="artifact.write",
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def write_bytes(self, relative: str | Path, data: bytes) -> Path:
        path = self.resolve(relative, mode="write")
        if len(data) > self.max_bytes:
            raise WorkspaceViolation(
                f"artifact would exceed the workspace byte budget ({self.max_bytes})",
                reason=ReasonCode.QUOTA_EXCEEDED,
                action="artifact.write",
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def read_text(self, relative: str | Path, *, max_bytes: int = 2_000_000) -> str:
        path = self.resolve(relative, mode="read")
        return path.read_text(encoding="utf-8", errors="replace")[:max_bytes]

    def list(self, relative: str | Path = ".", *, limit: int = 200) -> list[str]:
        directory = self.root if str(relative) in {"", "."} else self.resolve(relative)
        if not directory.exists():
            return []
        items: list[str] = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and limit > 0:
                items.append(str(path.relative_to(self.root)))
                limit -= 1
        return items

    def describe(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "writable": list(self.writable),
            "max_bytes": self.max_bytes,
        }


@dataclass(frozen=True)
class RegisteredRunner:
    """A scientific command with a fixed argv and validated parameters."""

    name: str
    program: str
    fixed_args: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    """Declared parameters; anything else is refused."""
    timeout_seconds: int = 900
    description: str = ""
    notes: str = ""

    def argv(self, params: dict[str, Any] | None = None) -> list[str]:
        supplied = dict(params or {})
        unknown = sorted(set(supplied) - set(self.parameters))
        if unknown:
            raise WorkspaceViolation(
                f"runner {self.name!r} does not accept parameter(s) {unknown}",
                reason=ReasonCode.REGISTERED_RUNNER_REQUIRED,
                action="workload.run",
            )
        argv = [self.program, *self.fixed_args]
        for key in self.parameters:
            if key not in supplied:
                continue
            value = supplied[key]
            if isinstance(value, bool):
                continue
            text = str(value)
            if not _PARAM_NAME.match(key) or not _SAFE_PARAM.match(text):
                raise WorkspaceViolation(
                    f"parameter {key!r}={text!r} is not a plain value",
                    reason=ReasonCode.REGISTERED_RUNNER_REQUIRED,
                    action="workload.run",
                    details={"parameter": key},
                )
            argv.extend([f"--{key.replace('_', '-')}", text])
        return argv

    def command(self, params: dict[str, Any] | None = None) -> str:
        return shlex.join(self.argv(params))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "program": self.program,
            "fixed_args": list(self.fixed_args),
            "parameters": list(self.parameters),
            "timeout_seconds": self.timeout_seconds,
            "description": self.description,
            "notes": self.notes,
        }


DEFAULT_RUNNERS: tuple[RegisteredRunner, ...] = (
    RegisteredRunner(
        name="ml.train",
        program="enzyme-x",
        fixed_args=("ml", "train"),
        parameters=("target_key", "dataset_id", "model_keys", "seed"),
        description="train registered models on a stored dataset version",
        notes="the workload is fixed; only the declared parameters vary",
    ),
    RegisteredRunner(
        name="ml.evaluate_locked_test",
        program="enzyme-x",
        fixed_args=("ml", "evaluate-locked-test"),
        parameters=("protocol_id",),
        description="evaluate one frozen locked-test protocol (operator action)",
    ),
    RegisteredRunner(
        name="hpc.submit",
        program="enzyme-x",
        fixed_args=("hpc", "submit"),
        parameters=("job_key",),
        description="submit one approved job through the operations layer",
    ),
    RegisteredRunner(
        name="research.workflow.run",
        program="enzyme-x",
        fixed_args=("research", "workflow", "run"),
        parameters=("session_id",),
    ),
    RegisteredRunner(
        name="dataset.validate",
        program="enzyme-x",
        fixed_args=("datasets", "validate"),
        parameters=("dataset_id",),
    ),
)


@dataclass(frozen=True)
class RunnerRegistry:
    """The only way an agent may start a process."""

    runners: tuple[RegisteredRunner, ...] = DEFAULT_RUNNERS
    _by_name: dict[str, RegisteredRunner] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_name", {runner.name: runner for runner in self.runners})

    def get(self, name: str) -> RegisteredRunner:
        runner = self._by_name.get(name)
        if runner is None:
            raise WorkspaceViolation(
                f"no registered runner named {name!r}; arbitrary commands are not allowed",
                reason=ReasonCode.REGISTERED_RUNNER_REQUIRED,
                action="workload.run",
                details={"registered": sorted(self._by_name)},
            )
        return runner

    def argv(self, name: str, params: dict[str, Any] | None = None) -> list[str]:
        return self.get(name).argv(params)

    def describe(self) -> dict[str, Any]:
        return {"runners": [runner.to_dict() for runner in self.runners]}


def session_workspace(root: Path | str, session_id: str) -> WorkspaceSandbox:
    """The sandbox for one session: ``<root>/<session_id>``, never the root itself."""

    if not session_id or "/" in session_id or "\\" in session_id or session_id in {".", ".."}:
        raise WorkspaceViolation(
            f"invalid session id for a workspace: {session_id!r}",
            reason=ReasonCode.WORKSPACE_ESCAPE,
            action="artifact.write",
        )
    return WorkspaceSandbox(root=Path(root) / session_id)


__all__ = [
    "DEFAULT_RUNNERS",
    "RegisteredRunner",
    "RunnerRegistry",
    "WorkspaceSandbox",
    "session_workspace",
]
