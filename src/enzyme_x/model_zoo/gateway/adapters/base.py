"""Shared machinery for typed NIM adapters.

An adapter owns exactly one NIM contract: it validates the typed request, builds
the payload field-by-field for *that* documented schema, calls the deployment
through the transport, parses the documented response fields, stores artefacts,
and returns an envelope that records what the output is and where it came from.

Adapters never inspect a raw ``dict`` and guess which NIM it belongs to, and they
never fall back to another model when their own NIM is unconfigured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

from enzyme_x.model_zoo.gateway.artifacts import (
    ArtifactStore,
    ModelExecutionRecord,
    default_artifact_store,
    sanitize_parameters,
)
from enzyme_x.model_zoo.gateway.capabilities import (
    ArtifactRef,
    Capability,
    EvidenceClass,
    OutputEnvelope,
)
from enzyme_x.model_zoo.gateway.deployments import NimDeployment, NimHealth
from enzyme_x.model_zoo.gateway.errors import NimNotConfigured, NimScopeBlocked
from enzyme_x.model_zoo.gateway.licensing import LicenceDecision, evaluate_licence
from enzyme_x.model_zoo.gateway.nim_catalog import NimSpec
from enzyme_x.model_zoo.gateway.transport import (
    NimResponse,
    NimTransport,
    payload_checksum,
    utc_now_iso,
)


class NimAdapter(ABC):
    """Base class: one capability, one NIM spec, one deployment."""

    capability: ClassVar[Capability]
    evidence_class: ClassVar[EvidenceClass] = EvidenceClass.COMPUTATIONAL_PREDICTION
    limitations: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        deployment: NimDeployment,
        transport: NimTransport,
        store: ArtifactStore | None = None,
        *,
        licence_policy: str = "enforce",
        scope: str | None = None,
    ) -> None:
        self.deployment = deployment
        self.transport = transport
        self.store = store or default_artifact_store()
        self.scope = scope
        self.licence: LicenceDecision = evaluate_licence(
            deployment.spec, hosted=deployment.hosted, policy=licence_policy
        )
        self.last_record: ModelExecutionRecord | None = None

    # -- identity ----------------------------------------------------------

    @property
    def spec(self) -> NimSpec:
        return self.deployment.spec

    @property
    def nim_key(self) -> str:
        return self.spec.key

    def health(self, *, timeout_seconds: float = 5.0) -> NimHealth:
        return self.transport.probe(self.deployment, timeout_seconds=timeout_seconds)

    # -- gates -------------------------------------------------------------

    def _require_ready(self) -> None:
        """Configuration and licence must be settled *before* any payload is built."""
        if not self.deployment.configured:
            raise NimNotConfigured(
                f"{self.spec.key} has no usable deployment: {self.deployment.reason}",
                details={"nim_key": self.spec.key, "profile": self.deployment.profile},
            )
        self.licence.require()

    def _require_scope(self, requested_scope: str | None) -> None:
        if self.spec.scope is None:
            return
        if requested_scope != self.spec.scope:
            raise NimScopeBlocked(
                f"{self.spec.key} is gated to the {self.spec.scope!r} research scope; "
                f"the request declared {requested_scope!r}",
                details={"nim_key": self.spec.key, "required_scope": self.spec.scope},
            )
        if self.scope is not None and self.scope != self.spec.scope:
            raise NimScopeBlocked(
                f"gateway scope {self.scope!r} does not match the required {self.spec.scope!r}",
                details={"nim_key": self.spec.key},
            )

    # -- execution ---------------------------------------------------------

    def _call(
        self,
        payload: dict[str, Any],
        *,
        cancel: Any = None,
        extra_headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> NimResponse:
        return self.transport.post_json(
            self.deployment,
            payload,
            extra_headers=extra_headers,
            cancel=cancel,
            timeout_seconds=timeout_seconds,
        )

    def _envelope(
        self,
        response: NimResponse,
        *,
        artifacts: list[ArtifactRef],
        warnings: Sequence[str | None] | None = None,
        limitations: Sequence[str] | None = None,
    ) -> OutputEnvelope:
        provided = [item for item in (warnings or []) if item]
        combined_warnings = list(dict.fromkeys([*provided, *response.warnings]))
        combined_warnings.extend(
            warning for warning in self.licence.warnings if warning not in combined_warnings
        )
        return OutputEnvelope(
            evidence_class=self.evidence_class,
            deployment=self.deployment.identity(response_checksum=response.payload_sha256),
            capability=self.capability,
            request_id=response.request_id,
            provider_request_id=response.provider_request_id,
            created_at=utc_now_iso(),
            duration_ms=response.duration_ms,
            attempts=response.attempts,
            warnings=combined_warnings,
            limitations=list(limitations or self.limitations),
            artifacts=artifacts,
        )

    def _record(
        self,
        envelope: OutputEnvelope,
        request_payload: dict[str, Any],
        response: NimResponse,
        *,
        parameters: dict[str, Any] | None = None,
        project_scope: str | None = None,
    ) -> ModelExecutionRecord:
        record = ModelExecutionRecord(
            execution_id=envelope.request_id or f"nim-{self.nim_key}",
            capability=self.capability,
            evidence_class=envelope.evidence_class,
            model_key=self.nim_key,
            nim_version=self.spec.nim_version,
            deployment=envelope.deployment,
            request_id=envelope.request_id or "",
            provider_request_id=envelope.provider_request_id,
            request_sha256=payload_checksum(request_payload),
            response_sha256=response.payload_sha256,
            started_at=envelope.created_at,
            finished_at=utc_now_iso(),
            duration_ms=envelope.duration_ms or 0,
            attempts=envelope.attempts,
            polled=response.polled,
            parameters=sanitize_parameters(parameters),
            artifacts=envelope.artifacts,
            warnings=envelope.warnings,
            limitations=envelope.limitations,
            project_scope=project_scope or self.spec.scope,
            local_checkpoint=False,
        )
        self.last_record = record
        self.store.write_record(record)
        return record

    # -- per-capability API ------------------------------------------------

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Secret-free description of the adapter's NIM contract."""


__all__ = ["NimAdapter"]
