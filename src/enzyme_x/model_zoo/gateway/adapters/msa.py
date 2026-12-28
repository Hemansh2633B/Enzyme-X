"""Multiple-sequence-alignment adapter for the BioNeMo MSA Search NIM.

Verified contract (MSA Search 2.6.0): ``POST /biology/colabfold/msa-search/predict``
with the fields in :class:`~enzyme_x.model_zoo.gateway.capabilities.MsaRequest`,
answered by ``{"alignments": {<database>: {<format>: <alignment text>}},
"metrics": {...}}``. ``max_msa_sequences`` is only sent when the caller sets it,
because 2.x rejects a value that differs from the container's
``NIM_GLOBAL_MAX_MSA_DEPTH`` and the client cannot know that value remotely.

Every alignment returned by the service is stored as a checksummed A3M/FASTA
artefact — an MSA is derived computed data, not a measurement.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.model_zoo.gateway.adapters.base import NimAdapter
from enzyme_x.model_zoo.gateway.artifacts import ArtifactFormat
from enzyme_x.model_zoo.gateway.capabilities import (
    ArtifactRef,
    Capability,
    EvidenceClass,
    MsaRequest,
    MsaResult,
)
from enzyme_x.model_zoo.gateway.errors import NimResponseInvalid
from enzyme_x.model_zoo.gateway.transport import NimResponse


class MsaSearchAdapter(NimAdapter):
    capability = Capability.MSA
    evidence_class = EvidenceClass.COMPUTATIONAL_PREDICTION
    limitations = (
        "Alignments depend on the database profile shipped with the container.",
        "An empty alignment is not evidence that the protein has no homologues; it may "
        "mean the searched databases do not cover that lineage.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": [
                "sequence",
                "databases",
                "search_type",
                "e_value",
                "iterations",
                "max_msa_sequences",
                "output_alignment_formats",
            ],
            "response_fields": ["alignments", "metrics"],
        }

    def search(self, request: MsaRequest, *, cancel: Any = None) -> MsaResult:
        self._require_ready()
        payload: dict[str, Any] = {
            "sequence": request.sequence,
            "databases": list(request.databases),
            "search_type": request.search_type,
            "e_value": request.e_value,
            "iterations": request.iterations,
            "output_alignment_formats": list(request.output_alignment_formats),
        }
        if request.max_msa_sequences is not None:
            payload["max_msa_sequences"] = request.max_msa_sequences
        response = self._call(payload, cancel=cancel)
        return self._parse(request, payload, response)

    def _parse(
        self, request: MsaRequest, payload: dict[str, Any], response: NimResponse
    ) -> MsaResult:
        alignments_raw = (
            response.payload.get("alignments") if isinstance(response.payload, dict) else None
        )
        if not isinstance(alignments_raw, dict) or not alignments_raw:
            raise NimResponseInvalid(
                "MSA response is missing a non-empty 'alignments' object",
                details={
                    "keys": sorted(response.payload) if isinstance(response.payload, dict) else []
                },
            )
        alignments: dict[str, dict[str, str]] = {}
        artifacts: list[ArtifactRef] = []
        for database, block in alignments_raw.items():
            if isinstance(block, str):
                records = {"a3m": block}
            elif isinstance(block, dict):
                records = {
                    str(fmt): str(text) for fmt, text in block.items() if isinstance(text, str)
                }
                if not records:
                    raise NimResponseInvalid(
                        f"alignment block for {database!r} has no alignment text"
                    )
            else:
                raise NimResponseInvalid(f"alignment block for {database!r} has an unknown shape")
            alignments[str(database)] = records
            for fmt, text in records.items():
                artifacts.append(
                    self.store.store_text(
                        text,
                        fmt=ArtifactFormat.A3M if fmt == "a3m" else ArtifactFormat.FASTA,
                        name=f"{database}-{fmt}",
                        model_key=self.nim_key,
                        nim_version=self.spec.nim_version,
                        deployment=self.deployment.profile,
                        request_id=response.request_id,
                    )
                )

        metrics = response.payload.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        envelope = self._envelope(
            response,
            artifacts=artifacts,
            warnings=(
                f"databases searched: {sorted(alignments)}",
                self._depth_warning(metrics, request),
            ),
        )
        self._record(
            envelope,
            payload,
            response,
            parameters={
                "databases": list(request.databases),
                "search_type": request.search_type,
                "e_value": request.e_value,
                "iterations": request.iterations,
                "max_msa_sequences": request.max_msa_sequences,
            },
        )
        return MsaResult(envelope=envelope, alignments=alignments, metrics=metrics)

    @staticmethod
    def _depth_warning(metrics: dict[str, Any], request: MsaRequest) -> str | None:
        depth = metrics.get("msa_depth")
        if depth is None:
            depth = metrics.get("num_alignments")
        if depth is None:
            return None
        try:
            depth_int = int(depth)
        except (TypeError, ValueError):
            return None
        if depth_int == 0:
            return "the service returned no alignment rows for this sequence"
        if request.max_msa_sequences is not None and depth_int > request.max_msa_sequences:
            return (
                f"alignment depth {depth_int} exceeds the requested cap "
                f"{request.max_msa_sequences}; the container limit may differ"
            )
        return None


__all__ = ["MsaSearchAdapter"]
