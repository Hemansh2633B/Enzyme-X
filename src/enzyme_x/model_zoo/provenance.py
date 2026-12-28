"""Complete provenance records for foundation-model inference.

Every embedding, structure, interaction hypothesis and structural
feature set produced by the model zoo carries a provenance record with:

- model key/id/version, checkpoint revision and (when known) checkpoint
  checksum;
- software versions of the relevant stack and the local hardware summary;
- the exact runtime configuration (device, precision, layers, seeds,
  windowing, prompt/conditioning inputs);
- wall-clock timestamps and any warnings/confidence scalars.

Provenance is written alongside artifacts (never inside the numeric
arrays) so results remain reconstructible without trusting the code that
produced them.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import sys
from datetime import UTC, datetime
from typing import Any

_DISTRIBUTIONS = {
    "numpy": "numpy",
    "biopython": "biopython",
    "torch": "torch",
    "transformers": "transformers",
    "esm": "esm",
    "chai_lab": "chai-lab",
    "boltz": "boltz",
}


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def software_versions() -> dict[str, str | None]:
    """Versions of the inference-relevant stack (``None`` = not installed)."""
    versions: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for label, dist in _DISTRIBUTIONS.items():
        versions[label] = _distribution_version(dist)
    return versions


def hardware_summary() -> dict[str, Any]:
    """Best-effort local hardware description (no accelerators assumed).

    GPU details, when needed, come from :mod:`enzyme_x.hpc.hardware`;
    this summary stays dependency-free so provenance works anywhere.
    """
    summary: dict[str, Any] = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
        "python_implementation": platform.python_implementation(),
    }
    try:
        from enzyme_x.hpc.hardware import discover_hardware

        summary["detected"] = discover_hardware()
    except Exception:  # noqa: BLE001 - provenance must never fail inference
        summary["detected"] = None
    return summary


def utcnow_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def build_provenance(
    *,
    model_key: str,
    model_id: str | None,
    model_revision: str | None = None,
    checkpoint_checksum: str | None = None,
    configuration: dict[str, Any] | None = None,
    device: str | None = None,
    dtype: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    warnings: list[str] | None = None,
    confidence: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one provenance record (JSON-serialisable)."""
    record: dict[str, Any] = {
        "model_key": model_key,
        "model_id": model_id,
        "model_revision": model_revision,
        "checkpoint_checksum_sha256": checkpoint_checksum,
        "software_versions": software_versions(),
        "hardware": hardware_summary(),
        "configuration": configuration or {},
        "device": device,
        "dtype": dtype,
        "started_at": started_at or utcnow_iso(),
        "finished_at": finished_at,
        "warnings": list(warnings or []),
        "confidence": confidence,
        "evidence_class": "computational_prediction",
    }
    if extra:
        record.update(extra)
    return record


def model_gateway_provenance(
    *,
    nim_key: str | None = None,
    profile: str | None = None,
    nim_version: str | None = None,
    endpoint_path: str | None = None,
    catalogue_verified_on: str | None = None,
) -> dict[str, Any]:
    """Identity block for a gateway (NIM) call, safe to store.

    Only the deployment *shape* is recorded — key name, profile, documented
    version and path. There is no field for a credential, and no endpoint host is
    written unless the caller passes one explicitly. ``local_checkpoint`` is
    ``False`` so remote output can never be mistaken for a local-weight result.
    """
    return {
        "execution_origin": "nim_gateway",
        "local_checkpoint": False,
        "nim_key": nim_key,
        "nim_version": nim_version,
        "deployment_profile": profile,
        "endpoint_path": endpoint_path,
        "catalogue_verified_on": catalogue_verified_on,
        "evidence_class": "computational_prediction_or_generated_hypothesis",
        "never_experimental_measurement": True,
    }
