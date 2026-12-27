"""Reproducible experiment manifests (Phase 7, §18).

Every research operation should leave a manifest identifying exactly what
ran: git commit, software/python versions, model + dataset identity,
configuration, seed, hardware, timestamps, runtime and output checksums.
Unsuccessful experiments keep their manifests — history is never deleted.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enzyme_x.hpc.hardware import discover_hardware


def _git_commit() -> str | None:
    exe = shutil.which("git")
    if not exe:
        return None
    try:
        completed = subprocess.run(
            [exe, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _package_versions() -> dict[str, str]:
    from importlib import metadata

    versions = {"python": platform.python_version()}
    for package in ("enzyme-x", "numpy", "scipy", "scikit-learn", "torch", "transformers"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    # Source-tree checkouts may not be pip-installed under the dist name.
    if versions.get("enzyme-x") == "not-installed":
        try:
            import enzyme_x

            versions["enzyme-x"] = str(getattr(enzyme_x, "__version__", "source-tree"))
        except Exception:  # noqa: BLE001
            versions["enzyme-x"] = "unknown"
    return versions


def canonical_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_experiment_manifest(
    *,
    experiment_id: str,
    operation: str,
    config: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    models: list[dict[str, Any]] | None = None,
    seed: int | None = None,
    started_at: datetime | None = None,
    ended_at: datetime | None = None,
    outputs: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    failures: list[str] | None = None,
    runtime_seconds: float | None = None,
) -> dict[str, Any]:
    """Build a manifest dict (without its own checksum), ready to seal/write."""
    return {
        "experiment_id": experiment_id,
        "operation": operation,
        "git_commit": _git_commit(),
        "software_versions": _package_versions(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "config": config or {},
        "dataset": dataset or {},
        "models": models or [],
        "seed": seed,
        "hardware": discover_hardware(),
        "started_at": (started_at or datetime.now(UTC)).isoformat(),
        "ended_at": (ended_at or datetime.now(UTC)).isoformat(),
        "runtime_seconds": runtime_seconds,
        "outputs": outputs or {},
        "metrics": metrics or {},
        "warnings": warnings or [],
        "failures": failures or [],
        "evidence_class": "computational",
    }


def seal_and_write_manifest(manifest: dict[str, Any], path: str | Path) -> dict[str, Any]:
    """Add ``manifest_sha256`` (over the unsealed payload) and write JSON."""
    sealed = dict(manifest)
    sealed.pop("manifest_sha256", None)
    sealed["manifest_sha256"] = canonical_sha256(sealed)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sealed, indent=2, sort_keys=True), encoding="utf-8")
    return sealed
