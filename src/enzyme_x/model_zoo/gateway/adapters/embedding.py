"""Embedding adapter for the BioNeMo ESM-2 NIM.

This is an **extension** of the long-standing
:class:`enzyme_x.model_zoo.providers.bionemo.BioNeMoProvider`, which remains the
embedding provider used by the existing pipeline. The new path adds the things a
production gateway needs — verified schema metadata, envelope classification,
checksummed artefacts and an execution record — without changing how the old
provider behaves.

Verified wire contract (ESM-2 NIM family): ``POST <base>/esm2/embeddings`` with
``{"sequence": "<protein>"}`` and one of ``{"embedding": [...]}`` (pooled) or
``{"embeddings": [[...]]}`` (per residue). The hosted endpoint for this model has
been reported retired, so the catalog marks the spec ``unverified_current`` and it
is refused unless an operator explicitly allows unverified endpoints.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.model_zoo.gateway.adapters.base import NimAdapter
from enzyme_x.model_zoo.gateway.capabilities import (
    ArtifactRef,
    Capability,
    EmbeddingRequest,
    EmbeddingResult,
    EvidenceClass,
)
from enzyme_x.model_zoo.gateway.errors import NimResponseInvalid
from enzyme_x.model_zoo.gateway.transport import NimResponse


def _as_vector(value: Any, *, where: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise NimResponseInvalid(
            f"{where} is not a non-empty numeric array", details={"field": where}
        )
    vector: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise NimResponseInvalid(
                f"{where} contains a non-numeric element", details={"field": where}
            )
        vector.append(float(item))
    return vector


def extract_embedding(payload: Any) -> tuple[list[float], list[list[float]] | None]:
    """Pull the pooled vector (and any per-residue matrix) out of an ESM-2 reply.

    The provider documents a pooled ``embedding`` array; some deployments answer
    with per-residue ``embeddings`` instead. Both are accepted, anything else is a
    hard error — silently returning a guessed shape would corrupt downstream work.
    """
    if isinstance(payload, list):
        return _as_vector(payload, where="embedding"), None
    if not isinstance(payload, dict):
        raise NimResponseInvalid("embedding response is not a JSON object")
    for wrapper in ("result", "data"):
        inner = payload.get(wrapper)
        if isinstance(inner, dict):
            return extract_embedding(inner)
    if "embedding" in payload:
        return _as_vector(payload["embedding"], where="embedding"), None
    if "embeddings" in payload:
        rows = payload["embeddings"]
        if not isinstance(rows, list) or not rows:
            raise NimResponseInvalid("embeddings is not a non-empty array")
        matrix = [_as_vector(row, where="embeddings[]") for row in rows]
        pooled = [sum(column) / len(column) for column in zip(*matrix, strict=True)]
        return pooled, matrix
    raise NimResponseInvalid(
        "embedding response has neither 'embedding' nor 'embeddings'",
        details={"keys": sorted(payload)},
    )


class EmbeddingNimAdapter(NimAdapter):
    """Typed embedding calls; matches ``BioNeMoProvider``'s documented shape."""

    capability = Capability.EMBEDDING
    evidence_class = EvidenceClass.COMPUTATIONAL_PREDICTION
    limitations = (
        "Embeddings are learned representations, not functional annotations.",
        "NIM ESM-2 truncates sequences beyond its documented window; check the length first.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": ["sequence"],
            "response_fields": ["embedding", "embeddings"],
        }

    def embed(self, request: EmbeddingRequest, *, cancel: Any = None) -> EmbeddingResult:
        self._require_ready()
        payload = {"sequence": request.sequence}
        response = self._call(payload, cancel=cancel)
        return self._parse(request, payload, response)

    def embed_sequence(self, sequence: str, *, pooling: str = "mean") -> EmbeddingResult:
        """Convenience wrapper used by the pipeline bridge."""
        return self.embed(EmbeddingRequest(sequence=sequence, pooling=pooling))

    def _parse(
        self, request: EmbeddingRequest, payload: dict[str, Any], response: NimResponse
    ) -> EmbeddingResult:
        vector, matrix = extract_embedding(response.payload)
        stored: list[ArtifactRef] = [
            self.store.store_json(
                {"sequence_length": len(request.sequence), "embedding": vector},
                name="embedding",
                model_key=self.nim_key,
                nim_version=self.spec.nim_version,
                deployment=self.deployment.profile,
                request_id=response.request_id,
            )
        ]
        envelope = self._envelope(
            response,
            artifacts=stored,
            warnings=(
                "per-residue embeddings averaged to a pooled vector"
                if matrix is not None and request.pooling == "mean"
                else None,
            ),
        )
        self._record(
            envelope,
            payload,
            response,
            parameters={"pooling": request.pooling, "sequence_length": len(request.sequence)},
        )
        return EmbeddingResult(
            envelope=envelope,
            vector=vector,
            residue_embeddings=matrix,
            dimension=len(vector),
            pooling=request.pooling,
        )


__all__ = ["EmbeddingNimAdapter", "extract_embedding"]
