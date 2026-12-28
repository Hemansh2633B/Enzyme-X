"""Protein-complex / interaction adapter for the Boltz-2 NIM (1.10.0).

Verified contract: ``POST /biology/mit/boltz2/predict`` (hosted:
``/v1/biology/mit/boltz2/predict``) with ``polymers[]``, ``ligands[]`` and the
sampling parameters, answered by parallel score arrays plus ``structures[]`` and
``affinities{}``.

Two rules are enforced here rather than left to the caller:

* the payload is **strictly validated before it is sent**, because Boltz-2
  rejects unknown fields with a 422 and its error body is ``{"error": "..."}``;
* ``affinity_pic50`` is labelled a *predicted* affinity. It is never reported as a
  measured IC50, a binding constant or a degradation rate.
"""

from __future__ import annotations

from typing import Any

from enzyme_x.model_zoo.gateway.adapters.base import NimAdapter
from enzyme_x.model_zoo.gateway.artifacts import ArtifactFormat
from enzyme_x.model_zoo.gateway.capabilities import (
    AffinityPrediction,
    ArtifactRef,
    Capability,
    ComplexRequest,
    ComplexResult,
    ComplexStructure,
    EvidenceClass,
)
from enzyme_x.model_zoo.gateway.errors import NimResponseInvalid
from enzyme_x.model_zoo.gateway.transport import NimResponse

_SCORE_FIELDS = (
    "confidence_scores",
    "ptm_scores",
    "iptm_scores",
    "ligand_iptm_scores",
    "protein_iptm_scores",
    "complex_plddt_scores",
    "complex_pde_scores",
    "complex_iplddt_scores",
    "complex_ipde_scores",
)


class Boltz2Adapter(NimAdapter):
    capability = Capability.COMPLEX
    evidence_class = EvidenceClass.COMPUTATIONAL_PREDICTION
    limitations = (
        "Structures and affinity values are predictions. affinity_pic50 is a model "
        "estimate, never a measured IC50, Kd or degradation rate.",
        "A predicted complex does not demonstrate that the interaction occurs in vitro or in vivo.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": [
                "polymers",
                "ligands",
                "constraints",
                "recycling_steps",
                "sampling_steps",
                "diffusion_samples",
                "output_format",
            ],
            "response_fields": ["structures", "confidence_scores", "affinities", "metrics"],
        }

    def predict(self, request: ComplexRequest, *, cancel: Any = None) -> ComplexResult:
        self._require_ready()
        payload = self._payload(request)
        response = self._call(payload, cancel=cancel)
        return self._parse(request, payload, response)

    # -- request -----------------------------------------------------------

    @staticmethod
    def _payload(request: ComplexRequest) -> dict[str, Any]:
        polymers: list[dict[str, Any]] = []
        for polymer in request.polymers:
            entry: dict[str, Any] = {
                "molecule_type": polymer.molecule_type,
                "sequence": polymer.sequence,
                "cyclic": polymer.cyclic,
            }
            if polymer.id:
                entry["id"] = polymer.id
            if polymer.msa:
                entry["msa"] = {
                    database: {"alignment": text, "format": "a3m", "rank": rank}
                    for rank, (database, text) in enumerate(polymer.msa.items())
                }
            if polymer.structural_templates:
                entry["structural_templates"] = [
                    {
                        "structure": template.structure,
                        "format": template.format,
                        **({"chain_id": template.chain_id} if template.chain_id else {}),
                    }
                    for template in polymer.structural_templates
                ]
            polymers.append(entry)

        ligands: list[dict[str, Any]] = []
        for ligand in request.ligands:
            entry = {"id": ligand.id} if ligand.id else {}
            if ligand.ccd:
                entry["ccd"] = ligand.ccd
            if ligand.smiles:
                entry["smiles"] = ligand.smiles
            if ligand.predict_affinity:
                entry["predict_affinity"] = True
            ligands.append(entry)

        payload: dict[str, Any] = {
            "polymers": polymers,
            "recycling_steps": request.recycling_steps,
            "sampling_steps": request.sampling_steps,
            "diffusion_samples": request.diffusion_samples,
            "output_format": request.output_format,
        }
        if ligands:
            payload["ligands"] = ligands
        return payload

    # -- response ----------------------------------------------------------

    def _parse(
        self, request: ComplexRequest, payload: dict[str, Any], response: NimResponse
    ) -> ComplexResult:
        body = response.payload
        if not isinstance(body, dict):
            raise NimResponseInvalid("Boltz-2 response is not a JSON object")
        raw_structures = body.get("structures")
        if not isinstance(raw_structures, list) or not raw_structures:
            raise NimResponseInvalid("Boltz-2 response has no 'structures' entries")

        arrays: dict[str, list[Any]] = {}
        for field in _SCORE_FIELDS:
            value = body.get(field)
            if value is None:
                continue
            if not isinstance(value, list):
                raise NimResponseInvalid(f"'{field}' is not an array", details={"field": field})
            if len(value) != len(raw_structures):
                raise NimResponseInvalid(
                    f"'{field}' has {len(value)} entries for {len(raw_structures)} structures",
                    details={"field": field},
                )
            arrays[field] = value

        structures: list[ComplexStructure] = []
        artifacts: list[ArtifactRef] = []
        for index, entry in enumerate(raw_structures):
            if not isinstance(entry, dict):
                raise NimResponseInvalid("Boltz-2 structure entry is not an object")
            text = entry.get("structure")
            if not isinstance(text, str) or not text.strip():
                raise NimResponseInvalid("Boltz-2 structure entry has no structure text")
            fmt = str(entry.get("format") or request.output_format).lower()
            artifacts.append(
                self.store.store_text(
                    text,
                    fmt=ArtifactFormat.CIF if fmt in {"cif", "mmcif"} else ArtifactFormat.PDB,
                    name=f"complex-{entry.get('name') or index}",
                    model_key=self.nim_key,
                    nim_version=self.spec.nim_version,
                    deployment=self.deployment.profile,
                    request_id=response.request_id,
                )
            )
            structures.append(
                ComplexStructure(
                    structure=text,
                    format=fmt,
                    confidence_score=_first(arrays.get("confidence_scores"), index),
                    complex_plddt_score=_first(arrays.get("complex_plddt_scores"), index),
                    complex_pde_score=_first(arrays.get("complex_pde_scores"), index),
                    ptm_score=_first(arrays.get("ptm_scores"), index),
                    iptm_score=_first(arrays.get("iptm_scores"), index),
                    ligand_iptm_score=_first(arrays.get("ligand_iptm_scores"), index),
                )
            )

        affinities = self._affinities(body.get("affinities"))
        raw_metrics = body.get("metrics")
        metrics: dict[str, Any] = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
        warnings: list[str] = []
        if affinities:
            warnings.append(
                "affinity values are Boltz-2 predictions, not measured activity or plastic "
                "degradation"
            )
        if "complex_pde_scores" not in arrays:
            warnings.append("complex PDE scores were not returned by this deployment")

        envelope = self._envelope(response, artifacts=artifacts, warnings=warnings)
        self._record(
            envelope,
            payload,
            response,
            parameters={
                "recycling_steps": request.recycling_steps,
                "sampling_steps": request.sampling_steps,
                "diffusion_samples": request.diffusion_samples,
                "polymers": len(request.polymers),
                "ligands": len(request.ligands),
                "affinity_requested": any(ligand.predict_affinity for ligand in request.ligands),
            },
        )
        return ComplexResult(
            envelope=envelope,
            structures=structures,
            affinities=affinities,
            metrics=metrics,
            format=structures[0].format,
        )

    @staticmethod
    def _affinities(raw: Any) -> dict[str, AffinityPrediction]:
        if not isinstance(raw, dict):
            return {}
        parsed: dict[str, AffinityPrediction] = {}
        for ligand_id, values in raw.items():
            if not isinstance(values, dict):
                continue
            parsed[str(ligand_id)] = AffinityPrediction(
                affinity_pic50=_first(values.get("affinity_pic50"), 0),
                affinity_pred_value=_first(values.get("affinity_pred_value"), 0),
                affinity_probability_binary=_first(values.get("affinity_probability_binary"), 0),
            )
        return parsed


def _first(values: Any, index: int) -> float | None:
    if not isinstance(values, list) or index >= len(values):
        return None
    value = values[index]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


__all__ = ["Boltz2Adapter"]
