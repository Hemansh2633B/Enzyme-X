"""The gateway object the rest of Enzyme-X talks to.

It ties together the catalog, deployment profiles, transport, adapters, licence
gate and router. Everything it reports is secret-free and every decision it makes
can be printed with its reasons.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.config import Settings, get_settings
from enzyme_x.model_zoo.gateway.adapters import ADAPTERS, create_nim_adapter
from enzyme_x.model_zoo.gateway.artifacts import ArtifactStore, default_artifact_store
from enzyme_x.model_zoo.gateway.capabilities import Capability, EvidenceClass
from enzyme_x.model_zoo.gateway.deployments import DeploymentRegistry, NimHealth
from enzyme_x.model_zoo.gateway.errors import NimNotConfigured
from enzyme_x.model_zoo.gateway.licensing import licence_register
from enzyme_x.model_zoo.gateway.nim_catalog import NIM_CATALOG, catalog_manifest, list_nim_specs
from enzyme_x.model_zoo.gateway.router import (
    Candidate,
    RouteDecision,
    RoutePolicy,
    Router,
    RouteRequest,
    nim_candidates,
)
from enzyme_x.model_zoo.gateway.transport import NimTransport, TransportConfig, default_transport

_TASK_TO_CAPABILITY = {
    "embedding": Capability.EMBEDDING,
    "sequence_generation+embedding": Capability.EMBEDDING,
    "structure_prediction": Capability.STRUCTURE,
    "interaction_prediction": Capability.COMPLEX,
    "msa": Capability.MSA,
}

_READY_STATUSES = {"implemented", "implemented-gated"}


class ModelGateway:
    """Facade over NIM deployments and the local model registry."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: NimTransport | None = None,
        store: ArtifactStore | None = None,
        profile: str | None = None,
        gpu_available: bool = False,
        available_vram_gb: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.deployments = DeploymentRegistry.from_settings(self.settings, profile=profile)
        self.transport = transport or default_transport(
            TransportConfig.from_settings(self.settings)
        )
        self.store = store or default_artifact_store()
        self.gpu_available = gpu_available
        self.available_vram_gb = available_vram_gb

    # -- introspection -----------------------------------------------------

    def health(self, nim_keys: list[str] | None = None) -> dict[str, Any]:
        """Probe configured deployments; unconfigured ones are reported, not raised."""
        report: dict[str, Any] = {"deployments": {}, "profile": self.settings.nim_profile}
        keys = nim_keys or sorted(self.deployments.deployments)
        for key in keys:
            deployment = self.deployments.get(key)
            if not deployment.configured:
                report["deployments"][key] = {
                    "state": "not_configured",
                    "detail": deployment.reason,
                }
                continue
            health: NimHealth = self.transport.probe(
                deployment, timeout_seconds=self.settings.nim_readiness_timeout_seconds
            )
            report["deployments"][key] = health.to_dict()
        return report

    def catalog(self) -> dict[str, Any]:
        return catalog_manifest()

    def licence_report(self) -> dict[str, Any]:
        return licence_register()

    def adapter(self, nim_key: str, *, scope: str | None = None) -> Any:
        return create_nim_adapter(
            nim_key,
            registry=self.deployments,
            transport=self.transport,
            store=self.store,
            licence_policy=self.settings.nim_licence_policy,
            scope=scope,
        )

    # -- routing -----------------------------------------------------------

    def local_candidates(self) -> list[Candidate]:
        from enzyme_x.model_zoo import registry  # noqa: PLC0415 - avoid an import cycle

        cards = registry.list_model_cards()
        candidates: list[Candidate] = []
        for card in cards:
            # Registry cards for NIMs are remote deployments; they are contributed
            # by nim_candidates() with their real readiness, so skip them here to
            # keep candidate keys unique.
            if card.key in NIM_CATALOG or card.status == "api-only":
                continue
            capability = _TASK_TO_CAPABILITY.get(card.task or "")
            if capability is None:
                continue
            candidates.append(
                Candidate(
                    key=card.key,
                    capability=capability,
                    kind="local",
                    accepts=frozenset({"sequence"})
                    if capability is Capability.EMBEDDING
                    else frozenset({"sequence", "msa"}),
                    ready=card.status in _READY_STATUSES,
                    unavailable_reason=None if card.status in _READY_STATUSES else card.status,
                    deterministic=True,
                    evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
                    cost_usd=0.0,
                    version=card.checkpoint_id,
                    notes=(card.status,),
                )
            )
        return candidates

    def candidates(self, policy: RoutePolicy | None = None) -> list[Candidate]:
        policy = policy or self.route_policy()
        return [
            *self.local_candidates(),
            *nim_candidates(deployments=self.deployments.deployments, policy=policy),
        ]

    def route_policy(self) -> RoutePolicy:
        return RoutePolicy.from_settings(
            self.settings, gpu_available=self.gpu_available, vram_gb=self.available_vram_gb
        )

    def router(self, policy: RoutePolicy | None = None) -> Router:
        policy = policy or self.route_policy()
        return Router(self.candidates(policy))

    def decide(self, request: RouteRequest, policy: RoutePolicy | None = None) -> RouteDecision:
        return self.router(policy).decide(request, policy or self.route_policy())

    def benchmark(
        self, request: RouteRequest, policy: RoutePolicy | None = None
    ) -> list[dict[str, Any]]:
        """Comparison table for benchmark tooling (no implicit 'best' label)."""
        return self.router(policy).compare(request, policy or self.route_policy())

    # -- direct calls ------------------------------------------------------

    def msa_search(self, request: Any, *, cancel: Any = None) -> Any:
        return self.adapter("nim-msa-search").search(request, cancel=cancel)

    def predict_structure(
        self, request: Any, *, cancel: Any = None, nim_key: str = "nim-openfold3"
    ) -> Any:
        return self.adapter(nim_key).predict(request, cancel=cancel)

    def predict_complex(self, request: Any, *, cancel: Any = None) -> Any:
        return self.adapter("nim-boltz2").predict(request, cancel=cancel)

    def embed(self, request: Any, *, cancel: Any = None) -> Any:
        return self.adapter("bionemo-esm2").embed(request, cancel=cancel)

    def design_sequences(self, request: Any, *, cancel: Any = None) -> Any:
        return self.adapter("nim-proteinmpnn").design(request, cancel=cancel)

    def generate_backbones(self, request: Any, *, cancel: Any = None) -> Any:
        return self.adapter("nim-rfdiffusion").generate(request, cancel=cancel)

    def describe(self) -> dict[str, Any]:
        return {
            "profile": self.settings.nim_profile,
            "routing_policy": self.settings.nim_routing_policy,
            "licence_policy": self.settings.nim_licence_policy,
            "pet_scope_enabled": self.settings.pet_design_scope_enabled,
            "adapters": sorted(ADAPTERS),
            "catalog": catalog_manifest()["summary"],
            "deployments": self.deployments.report()["deployments"],
            "unsupported": [
                {"nim_key": spec.key, "reason": spec.blocked_reason}
                for spec in list_nim_specs(integrated=False)
            ],
        }


def require_configured(gateway: ModelGateway, nim_key: str) -> Any:
    deployment = gateway.deployments.get(nim_key)
    if not deployment.configured:
        raise NimNotConfigured(
            f"{nim_key} is not configured: {deployment.reason}",
            details={"nim_key": nim_key, "profile": deployment.profile},
        )
    return deployment


__all__ = ["ModelGateway", "require_configured"]
