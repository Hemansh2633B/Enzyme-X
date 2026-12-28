"""Structure-prediction adapters: OpenFold3 (1.7.0) and OpenFold2 (2.6.0).

The two NIMs do **not** share a schema, which is exactly why they get separate
adapters:

* OpenFold3 takes ``inputs[].molecules[]`` with typed molecules, per-molecule
  MSA blocks (``{db: {format: {alignment, format}}}``), at most three databases
  and at most four molecules, and answers
  ``outputs[].structures_with_scores[]``.
* OpenFold2 takes a flat ``sequence`` + ``alignments`` + ``selected_models`` and
  answers ``structures_in_ranked_order``.

Both return predicted structures with confidence metrics; those metrics are
model confidence, never experimental quality, and the adapter says so in the
envelope. Structures are stored as checksummed mmCIF/PDB artefacts.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.model_zoo.gateway.adapters.base import NimAdapter
from enzyme_x.model_zoo.gateway.artifacts import ArtifactFormat
from enzyme_x.model_zoo.gateway.capabilities import (
    ArtifactRef,
    Capability,
    EvidenceClass,
    StructureMolecule,
    StructureRequest,
    StructureResult,
    StructureSample,
)
from enzyme_x.model_zoo.gateway.errors import NimRequestInvalid, NimResponseInvalid
from enzyme_x.model_zoo.gateway.transport import NimResponse

_CONFIDENCE_KEYS = (
    "confidence_score",
    "complex_plddt_score",
    "complex_pde_score",
    "ptm_score",
    "iptm_score",
)


def serialize_msa(msa: dict[str, str] | None) -> dict[str, Any] | None:
    """``{db: a3m text}`` → the documented ``{db: {"a3m": {alignment, format}}}``."""
    if not msa:
        return None
    return {
        database: {"a3m": {"alignment": text, "format": "a3m"}} for database, text in msa.items()
    }


def require_structure_text(value: Any, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NimResponseInvalid(f"{where} is not structure text", details={"field": where})
    head = value.lstrip()[:200]
    if head.startswith("<") or head.startswith("{"):
        raise NimResponseInvalid(
            f"{where} looks like markup/JSON rather than a coordinate file",
            details={"field": where},
        )
    return value


class OpenFold3Adapter(NimAdapter):
    capability = Capability.STRUCTURE
    evidence_class = EvidenceClass.COMPUTATIONAL_PREDICTION
    limitations = (
        "Predicted coordinates and pLDDT/PTM are model outputs, not experimental "
        "structures; pLDDT is not a binding or activity measurement.",
        "Predictions are only as good as the MSA and templates supplied.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": [
                "request_id",
                "inputs[].input_id",
                "inputs[].molecules",
                "inputs[].diffusion_samples",
                "inputs[].output_format",
            ],
            "response_fields": ["outputs[].structures_with_scores"],
        }

    def predict(self, request: StructureRequest, *, cancel: Any = None) -> StructureResult:
        self._require_ready()
        payload = self._payload(request)
        response = self._call(payload, cancel=cancel)
        return self._parse(request, payload, response)

    # -- request -----------------------------------------------------------

    def _payload(self, request: StructureRequest) -> dict[str, Any]:
        molecules = [self._molecule(molecule) for molecule in request.molecules]
        group: dict[str, Any] = {
            "molecules": molecules,
            "diffusion_samples": request.diffusion_samples,
            "output_format": request.output_format,
        }
        if request.input_id:
            group["input_id"] = request.input_id
        payload: dict[str, Any] = {"inputs": [group]}
        if request.request_id:
            payload["request_id"] = request.request_id
        return payload

    @staticmethod
    def _molecule(molecule: StructureMolecule) -> dict[str, Any]:
        entry: dict[str, Any] = {"type": molecule.type, "sequence": molecule.sequence}
        if molecule.id:
            entry["id"] = molecule.id
        msa = serialize_msa(molecule.msa)
        if msa:
            entry["msa"] = msa
        paired = serialize_msa(molecule.paired_msa)
        if paired:
            entry["paired_msa"] = paired
        if molecule.templates:
            if molecule.type != "protein":
                raise NimRequestInvalid("structural templates are only valid for proteins")
            entry["templates"] = [
                {
                    "cif": template.structure,
                    **({"chain_id": template.chain_id} if template.chain_id else {}),
                }
                for template in molecule.templates
            ]
        return entry

    # -- response ----------------------------------------------------------

    def _parse(
        self, request: StructureRequest, payload: dict[str, Any], response: NimResponse
    ) -> StructureResult:
        body = response.payload
        if not isinstance(body, dict):
            raise NimResponseInvalid("OpenFold3 response is not a JSON object")
        outputs = body.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            raise NimResponseInvalid("OpenFold3 response has no 'outputs' array")
        first = outputs[0]
        if not isinstance(first, dict):
            raise NimResponseInvalid("OpenFold3 output entry is not an object")
        structures = first.get("structures_with_scores")
        if not isinstance(structures, list) or not structures:
            raise NimResponseInvalid(
                "OpenFold3 output has no 'structures_with_scores' entries",
                details={"keys": sorted(first)},
            )
        samples: list[StructureSample] = []
        artifacts: list[ArtifactRef] = []
        for index, entry in enumerate(structures):
            if not isinstance(entry, dict):
                raise NimResponseInvalid("structure entry is not an object")
            text = require_structure_text(
                entry.get("structure") or entry.get("structure_text"),
                where=f"structures_with_scores[{index}].structure",
            )
            fmt = str(entry.get("format") or request.output_format).lower()
            artifact = self.store.store_text(
                text,
                fmt=ArtifactFormat.CIF if fmt == "cif" else ArtifactFormat.PDB,
                name=f"structure-{index}",
                model_key=self.nim_key,
                nim_version=self.spec.nim_version,
                deployment=self.deployment.profile,
                request_id=response.request_id,
            )
            artifacts.append(artifact)
            samples.append(
                StructureSample(
                    structure=text,
                    format=fmt,
                    confidence_score=_score(entry, "confidence_score"),
                    complex_plddt_score=_score(entry, "complex_plddt_score"),
                    complex_pde_score=_score(entry, "complex_pde_score"),
                    ptm_score=_score(entry, "ptm_score"),
                    iptm_score=_score(entry, "iptm_score"),
                )
            )
        envelope = self._envelope(
            response,
            artifacts=artifacts,
            warnings=(
                "scores are predicted confidence metrics, not measured quality"
                if any(
                    _score(entry, "confidence_score") is not None
                    for entry in structures
                    if isinstance(entry, dict)
                )
                else None,
            ),
        )
        self._record(
            envelope,
            payload,
            response,
            parameters={
                "diffusion_samples": request.diffusion_samples,
                "output_format": request.output_format,
                "molecules": [molecule.type for molecule in request.molecules],
                "msa_databases": sorted(
                    {db for molecule in request.molecules for db in (molecule.msa or {})}
                ),
            },
        )
        return StructureResult(
            envelope=envelope,
            samples=samples,
            format=samples[0].format,
            request_id=body.get("request_id") if isinstance(body.get("request_id"), str) else None,
        )


class OpenFold2Adapter(NimAdapter):
    capability = Capability.STRUCTURE
    evidence_class = EvidenceClass.COMPUTATIONAL_PREDICTION
    limitations = (
        "Predicted coordinates and pLDDT/PTM are model outputs, not experimental structures.",
        "OpenFold2 requires an A3M alignment; it does not search databases itself.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": [
                "sequence",
                "input_id",
                "alignments",
                "selected_models",
                "use_templates",
            ],
            "response_fields": ["structures_in_ranked_order", "metrics"],
        }

    def predict(
        self,
        sequence: str,
        alignments: dict[str, str],
        *,
        input_id: str | None = None,
        selected_models: list[int] | None = None,
        cancel: Any = None,
    ) -> StructureResult:
        self._require_ready()
        if not alignments:
            raise NimRequestInvalid("OpenFold2 requires at least one A3M alignment")
        payload: dict[str, Any] = {
            "sequence": sequence,
            "alignments": serialize_msa(alignments),
        }
        if input_id:
            payload["input_id"] = input_id
        if selected_models:
            payload["selected_models"] = selected_models
        response = self._call(payload, cancel=cancel)

        body = response.payload
        entries = body.get("structures_in_ranked_order") if isinstance(body, dict) else None
        if not isinstance(entries, list) or not entries:
            raise NimResponseInvalid(
                "OpenFold2 response has no 'structures_in_ranked_order' entries",
                details={"keys": sorted(body) if isinstance(body, dict) else []},
            )
        samples: list[StructureSample] = []
        artifacts: list[ArtifactRef] = []
        for index, entry in enumerate(entries):
            if isinstance(entry, str):
                text, scores = entry, {}
            elif isinstance(entry, dict):
                text = require_structure_text(
                    entry.get("structure") or entry.get("structure_text"),
                    where=f"structures_in_ranked_order[{index}]",
                )
                scores = entry
            else:
                raise NimResponseInvalid("OpenFold2 structure entry has an unknown shape")
            artifacts.append(
                self.store.store_text(
                    text,
                    fmt=ArtifactFormat.PDB,
                    name=f"structure-{index}",
                    model_key=self.nim_key,
                    nim_version=self.spec.nim_version,
                    deployment=self.deployment.profile,
                    request_id=response.request_id,
                )
            )
            samples.append(
                StructureSample(
                    structure=text,
                    format="pdb",
                    confidence_score=_score(scores, "confidence_score") or _score(scores, "plddt"),
                    ptm_score=_score(scores, "ptm_score") or _score(scores, "ptm"),
                )
            )
        envelope = self._envelope(response, artifacts=artifacts)
        self._record(
            envelope,
            payload,
            response,
            parameters={"sequence_length": len(sequence), "selected_models": selected_models},
        )
        return StructureResult(envelope=envelope, samples=samples, format="pdb")


def _score(entry: Any, key: str) -> float | None:
    if not isinstance(entry, dict):
        return None
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


__all__ = ["OpenFold2Adapter", "OpenFold3Adapter", "require_structure_text", "serialize_msa"]
