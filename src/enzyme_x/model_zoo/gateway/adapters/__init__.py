"""One typed adapter per supported NIM, plus a lookup.

The mapping is deliberately explicit: a NIM key with no entry is not silently
served by a neighbouring adapter, it is reported as unsupported.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.model_zoo.gateway.adapters.base import NimAdapter
from enzyme_x.model_zoo.gateway.adapters.complex import Boltz2Adapter
from enzyme_x.model_zoo.gateway.adapters.embedding import EmbeddingNimAdapter
from enzyme_x.model_zoo.gateway.adapters.generation import ProteinMpnnAdapter, RFdiffusionAdapter
from enzyme_x.model_zoo.gateway.adapters.msa import MsaSearchAdapter
from enzyme_x.model_zoo.gateway.adapters.structure import OpenFold2Adapter, OpenFold3Adapter
from enzyme_x.model_zoo.gateway.artifacts import ArtifactStore
from enzyme_x.model_zoo.gateway.deployments import DeploymentRegistry, NimDeployment
from enzyme_x.model_zoo.gateway.errors import RoutingError
from enzyme_x.model_zoo.gateway.transport import NimTransport, default_transport

ADAPTERS: dict[str, type[NimAdapter]] = {
    "bionemo-esm2": EmbeddingNimAdapter,
    "nim-msa-search": MsaSearchAdapter,
    "nim-openfold3": OpenFold3Adapter,
    "nim-openfold2": OpenFold2Adapter,
    "nim-boltz2": Boltz2Adapter,
    "nim-proteinmpnn": ProteinMpnnAdapter,
    "nim-rfdiffusion": RFdiffusionAdapter,
}


def create_nim_adapter(
    nim_key: str,
    *,
    deployment: NimDeployment | None = None,
    registry: DeploymentRegistry | None = None,
    transport: NimTransport | None = None,
    store: ArtifactStore | None = None,
    licence_policy: str = "enforce",
    scope: str | None = None,
) -> NimAdapter:
    """Build the adapter for ``nim_key``, or explain why it cannot exist.

    Unsupported NIMs raise :class:`RoutingError` carrying the catalog's
    ``evaluated-not-integrated`` reason instead of falling back to another model.
    """
    adapter_cls = ADAPTERS.get(nim_key)
    if adapter_cls is None:
        from enzyme_x.model_zoo.gateway.nim_catalog import NIM_CATALOG  # noqa: PLC0415

        spec = NIM_CATALOG.get(nim_key)
        reason = spec.blocked_reason if spec is not None else "unknown NIM key"
        raise RoutingError(
            f"{nim_key} has no typed adapter: {reason}",
            reason="evaluated_not_integrated",
            details={"nim_key": nim_key, "integrated": False},
        )
    if deployment is None:
        resolved = registry or DeploymentRegistry.from_settings()
        deployment = resolved.get(nim_key)
    return adapter_cls(
        deployment,
        transport or default_transport(),
        store,
        licence_policy=licence_policy,
        scope=scope,
    )


def adapter_names() -> list[str]:
    return sorted(ADAPTERS)


def describe_adapters() -> list[dict[str, Any]]:
    from enzyme_x.model_zoo.gateway.nim_catalog import get_nim_spec  # noqa: PLC0415

    rows: list[dict[str, Any]] = []
    for key, adapter_cls in sorted(ADAPTERS.items()):
        spec = get_nim_spec(key)
        rows.append(
            {
                "nim_key": key,
                "adapter": adapter_cls.__name__,
                "capability": spec.capability.value,
                "nim_version": spec.nim_version,
                "endpoint_path": spec.endpoint_path,
                "evidence_class": spec.evidence_class.value,
                "scope": spec.scope,
                "verification": spec.verification,
            }
        )
    return rows


__all__ = [
    "ADAPTERS",
    "Boltz2Adapter",
    "EmbeddingNimAdapter",
    "MsaSearchAdapter",
    "NimAdapter",
    "OpenFold2Adapter",
    "OpenFold3Adapter",
    "ProteinMpnnAdapter",
    "RFdiffusionAdapter",
    "adapter_names",
    "create_nim_adapter",
    "describe_adapters",
]
