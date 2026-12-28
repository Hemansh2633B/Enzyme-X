"""Operator-configured remote compute — an interface, not a credential store.

Enzyme-X does not ship Kaggle, Colab or any third-party compute credentials, and it never
reads them from the environment on your behalf. What it offers is a narrow extension
point: an operator points ``ENZYME_X_HPC_REMOTE_EXECUTOR`` at a ``module:factory`` that
returns a ``RemoteExecutor``. That factory owns transport, authentication and host
configuration; this module only validates the description it is handed, refuses anything
that looks like an embedded secret, and hands back the scheduler to submit through.

With nothing configured, ``load_remote_executor`` raises ``RemoteNotConfigured`` with the
exact thing an operator has to set. The default ``local``/``slurm`` schedulers are
unaffected.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.hpc.operations.workloads import RemoteNotConfigured
from enzyme_x.hpc.scheduler import Scheduler

REMOTE_SETTING = "hpc_remote_executor"
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
SECRET_MARKERS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY", "PRIVATE_KEY")


class RemoteTarget(NormalizedModel):
    """A host this deployment may submit to, described without secrets."""

    name: str
    transport: str = "ssh"
    host: str | None = None
    user: str | None = None
    scheduler: str = "slurm"
    partition: str | None = None
    account: str | None = None
    work_root: str | None = None
    notes: str | None = None

    def validate_for_use(self) -> RemoteTarget:
        for field_name in ("name", "transport", "scheduler"):
            if not SAFE_NAME.match(str(getattr(self, field_name) or "")):
                raise RemoteNotConfigured(
                    f"remote target {field_name} {getattr(self, field_name)!r} must match "
                    "[A-Za-z0-9._-]"
                )
        if self.host and ("@" in self.host or "://" in self.host):
            raise RemoteNotConfigured(
                "remote host must be a bare hostname: put credentials in the operator's own "
                "ssh configuration, never in this setting"
            )
        if self.work_root and not self.work_root.startswith("/"):
            raise RemoteNotConfigured("remote work_root must be an absolute path")
        return self


@runtime_checkable
class RemoteExecutor(Protocol):
    """What a configured remote executor must provide."""

    def describe(self) -> dict[str, Any]:
        """A description containing no credentials."""

    def scheduler(self, store_dir: Any) -> Scheduler:
        """A scheduler bound to this deployment's remote store directory."""


class CommandLineRemoteExecutor:
    """Concrete executor driven by an operator-supplied command runner.

    ``command_runner(argv, *, stdin=None) -> (exit_code, stdout, stderr)`` is expected to
    run the command on the remote host (for example ``ssh host -- ...``). Building that
    runner — including any key path or agent — is the operator's job.
    """

    def __init__(
        self,
        target: RemoteTarget,
        command_runner: Callable[..., Any],
        *,
        description: dict[str, Any] | None = None,
    ) -> None:
        self.target = target.validate_for_use()
        self._command_runner = command_runner
        self._description = dict(description or {})

    def describe(self) -> dict[str, Any]:
        payload = {
            "name": self.target.name,
            "transport": self.target.transport,
            "scheduler": self.target.scheduler,
            "host": self.target.host,
            "user": self.target.user,
            "partition": self.target.partition,
            "account": self.target.account,
            "work_root": self.target.work_root,
            "auth": "held by the operator's transport, not by Enzyme-X",
        }
        payload.update(self._description)
        _reject_secret_keys(payload)
        return payload

    def scheduler(self, store_dir: Any) -> Scheduler:
        from enzyme_x.hpc.scheduler import SlurmScheduler

        if self.target.scheduler != "slurm":
            raise RemoteNotConfigured(
                f"remote target {self.target.name!r} declares scheduler "
                f"{self.target.scheduler!r}; only 'slurm' has a tested remote path"
            )
        return SlurmScheduler(
            store_dir,
            partition=self.target.partition,
            account=self.target.account,
            command_runner=self._command_runner,
        )


def _reject_secret_keys(payload: Any, trail: str = "") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = f"{trail}.{key}" if trail else str(key)
            if any(marker in str(key).upper() for marker in SECRET_MARKERS):
                raise RemoteNotConfigured(
                    f"remote executor description contains a secret-looking key {name!r}: "
                    "credentials stay in the operator's transport configuration"
                )
            _reject_secret_keys(value, name)
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _reject_secret_keys(value, f"{trail}[{index}]")


def load_remote_executor(settings: Any) -> RemoteExecutor:
    """Import and validate the operator-configured remote executor."""
    reference = str(getattr(settings, REMOTE_SETTING, "") or "").strip()
    if not reference:
        raise RemoteNotConfigured(
            "no remote executor is configured. This deployment submits to the local host or "
            "to a Slurm cluster it can already reach. To add remote compute, an operator sets "
            "ENZYME_X_HPC_REMOTE_EXECUTOR=<module>:<factory> where the factory returns a "
            "remote executor; Enzyme-X itself stores no credentials and ships no "
            "third-party compute access."
        )
    module_name, _, factory_name = reference.partition(":")
    if not module_name or not factory_name:
        raise RemoteNotConfigured(
            f"{REMOTE_SETTING} must be '<module>:<factory>', got {reference!r}"
        )
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RemoteNotConfigured(
            f"remote executor module {module_name!r} could not be imported: {exc}"
        ) from exc
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise RemoteNotConfigured(f"{module_name!r} has no callable {factory_name!r}")
    executor = factory(settings)
    if not isinstance(executor, RemoteExecutor):
        raise RemoteNotConfigured(
            f"{reference} returned {type(executor).__name__}, which does not implement "
            "describe()/scheduler()"
        )
    _reject_secret_keys(executor.describe())
    return executor


__all__ = [
    "REMOTE_SETTING",
    "SAFE_NAME",
    "CommandLineRemoteExecutor",
    "RemoteExecutor",
    "RemoteTarget",
    "load_remote_executor",
]
