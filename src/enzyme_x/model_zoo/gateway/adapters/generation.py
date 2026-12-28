"""PETase-scoped generative adapters: ProteinMPNN (1.2.0) and RFdiffusion (2.3.0).

Both are gated on the declared PET-degrading-enzyme research scope. The gate is
not cosmetic: generative design is the one place where plausible-looking output
could be mistaken for a validated enzyme, so the request must name the scope and a
rationale, and the result is classified ``generated_hypothesis``.

Two documented pipeline behaviours are handled explicitly:

* ProteinMPNN's ``mfasta`` **echoes the input backbone as its first record**. That
  record is dropped and the drop is recorded, because it is a wild-type copy, not
  a design (an earlier pipeline silently ranked poly-glycine as a design).
* RFdiffusion **relabels chains**: the designed region becomes chain ``A`` and the
  retained target segments are concatenated into chain ``B``. This is written into
  the limitations so downstream code cannot assume the original numbering.
"""

from __future__ import annotations

import re
from typing import Any

from enzyme_x.model_zoo.gateway.adapters.base import NimAdapter
from enzyme_x.model_zoo.gateway.artifacts import ArtifactFormat, ArtifactStoreError
from enzyme_x.model_zoo.gateway.capabilities import (
    ArtifactRef,
    CandidateDesign,
    CandidateGenerationRequest,
    CandidateGenerationResult,
    Capability,
    EvidenceClass,
    SequenceDesignRequest,
    SequenceDesignResult,
)
from enzyme_x.model_zoo.gateway.errors import NimResponseInvalid
from enzyme_x.model_zoo.gateway.transport import NimResponse

_THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

_SCORE = re.compile(r"(?:^|[,\s])score=(-?\d+(?:\.\d+)?)")
_GLOBAL_SCORE = re.compile(r"global_score=(-?\d+(?:\.\d+)?)")
_SEQ_RECOVERY = re.compile(r"seq_recovery=(\d+(?:\.\d+)?)")


def pdb_sequence(pdb_text: str, chain: str | None = None) -> str:
    """One-letter sequence from CA records, in file order (first model only)."""
    residues: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for line in pdb_text.splitlines():
        record = line[:6]
        if record == "ENDMDL":
            break
        if record not in {"ATOM  ", "HETATM"}:
            continue
        name = line[12:16].strip()
        if name != "CA":
            continue
        chain_id = line[21]
        if chain is not None and chain_id != chain:
            continue
        key = (chain_id, line[22:26].strip(), line[26])
        if key in seen:
            continue
        seen.add(key)
        one = _THREE_TO_ONE.get(line[17:20].strip().upper(), "X")
        residues.append(one)
    return "".join(residues)


def parse_mfasta(mfasta: str) -> list[tuple[str, str]]:
    """Parse MPNN FASTA-ish output into ``(header, sequence)`` pairs."""
    if not isinstance(mfasta, str) or ">" not in mfasta:
        raise NimResponseInvalid("mfasta is empty or not FASTA-formatted")
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for line in mfasta.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks).strip().replace("/", "")))
            header = line[1:].strip()
            chunks = []
        elif line.strip():
            chunks.append(line.strip())
    if header is not None:
        records.append((header, "".join(chunks).strip().replace("/", "")))
    return [(head, seq) for head, seq in records if seq]


def _design_from_record(header: str, sequence: str) -> CandidateDesign:
    score = _SCORE.search(header) or _GLOBAL_SCORE.search(header)
    recovery = _SEQ_RECOVERY.search(header)
    notes: list[str] = []
    if recovery:
        notes.append(f"in-silico sequence recovery {recovery.group(1)}")
    return CandidateDesign(
        sequence=sequence,
        score=float(score.group(1)) if score else None,
        notes="; ".join(notes) or None,
    )


class ProteinMpnnAdapter(NimAdapter):
    capability = Capability.CANDIDATE_GENERATION
    evidence_class = EvidenceClass.GENERATED_HYPOTHESIS
    limitations = (
        "Designed sequences are in-silico hypotheses. They require folding checks, "
        "expression, activity assays and stability measurements before any claim.",
        "The first ProteinMPNN record echoes the input backbone and is not a design.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": [
                "input_pdb",
                "input_pdb_chains",
                "num_seq_per_target",
                "sampling_temp",
                "random_seed",
                "ca_only",
            ],
            "response_fields": ["mfasta", "scores", "probs"],
        }

    def design(self, request: SequenceDesignRequest, *, cancel: Any = None) -> SequenceDesignResult:
        self._require_ready()
        self._require_scope(request.project_scope)
        payload: dict[str, Any] = {
            "input_pdb": request.input_pdb,
            # The documented schema takes a list even for one temperature.
            "sampling_temp": [request.sampling_temp],
            "num_seq_per_target": request.num_seq_per_target,
            "ca_only": request.ca_only,
        }
        if request.random_seed is not None:
            payload["random_seed"] = request.random_seed
        if request.input_pdb_chains:
            payload["input_pdb_chains"] = list(request.input_pdb_chains)
        response = self._call(payload, cancel=cancel)
        return self._parse(request, payload, response)

    def _parse(
        self, request: SequenceDesignRequest, payload: dict[str, Any], response: NimResponse
    ) -> SequenceDesignResult:
        body = response.payload
        if not isinstance(body, dict):
            raise NimResponseInvalid("ProteinMPNN response is not a JSON object")
        mfasta = body.get("mfasta")
        if not isinstance(mfasta, str) or not mfasta.strip():
            raise NimResponseInvalid("ProteinMPNN response has no 'mfasta' text")
        records = parse_mfasta(mfasta)

        backbone = pdb_sequence(request.input_pdb)
        echoed = False
        if records:
            header, first_sequence = records[0]
            is_input_header = header.split(",")[0].strip().lower() in {"input", "wt", "wildtype"}
            if first_sequence == backbone or is_input_header:
                records = records[1:]
                echoed = True
        if not records:
            raise NimResponseInvalid(
                "ProteinMPNN returned only the echoed input backbone; no designs were produced"
            )

        designs = [_design_from_record(header, sequence) for header, sequence in records]
        stored: list[ArtifactRef] = []
        try:
            stored.append(
                self.store.store_text(
                    mfasta,
                    fmt=ArtifactFormat.FASTA,
                    name="designs",
                    model_key=self.nim_key,
                    nim_version=self.spec.nim_version,
                    deployment=self.deployment.profile,
                    request_id=response.request_id,
                )
            )
        except ArtifactStoreError as exc:  # pragma: no cover - defensive
            raise NimResponseInvalid(f"ProteinMPNN output is not storable FASTA: {exc}") from exc
        if isinstance(body.get("scores"), list):
            stored.append(
                self.store.store_json(
                    body["scores"],
                    name="scores",
                    model_key=self.nim_key,
                    nim_version=self.spec.nim_version,
                    deployment=self.deployment.profile,
                    request_id=response.request_id,
                )
            )

        warnings = []
        if echoed:
            warnings.append(
                "the first mfasta record echoed the input backbone and was dropped; "
                f"{len(designs)} designs remain"
            )
        envelope = self._envelope(response, artifacts=stored, warnings=warnings)
        self._record(
            envelope,
            payload,
            response,
            parameters={
                "num_seq_per_target": request.num_seq_per_target,
                "sampling_temp": request.sampling_temp,
                "ca_only": request.ca_only,
            },
            project_scope=request.project_scope,
        )
        return SequenceDesignResult(
            envelope=envelope,
            designs=designs,
            model_key=self.nim_key,
            project_scope=request.project_scope,
            echoed_input_dropped=echoed,
            raw_fasta=stored[0] if stored else None,
        )


class RFdiffusionAdapter(NimAdapter):
    capability = Capability.CANDIDATE_GENERATION
    evidence_class = EvidenceClass.GENERATED_HYPOTHESIS
    limitations = (
        "Generated backbones are design hypotheses with no guarantee of foldability, "
        "expression, stability or PET-degrading activity.",
        "RFdiffusion relabels chains: the designed region becomes chain A and retained "
        "target segments are concatenated into chain B, so original numbering is lost.",
    )

    def describe(self) -> dict[str, Any]:
        return {
            **self.deployment.describe(),
            "adapter": type(self).__name__,
            "request_fields": [
                "input_pdb",
                "contigs",
                "hotspot_res",
                "diffusion_steps",
                "random_seed",
            ],
            "response_fields": ["output_pdb", "elapsed_ms"],
        }

    def generate(
        self, request: CandidateGenerationRequest, *, cancel: Any = None
    ) -> CandidateGenerationResult:
        self._require_ready()
        self._require_scope(request.project_scope)
        payload: dict[str, Any] = {
            "input_pdb": request.target_pdb,
            "contigs": request.contigs,
            "diffusion_steps": request.diffusion_steps,
        }
        if request.hotspot_res:
            payload["hotspot_res"] = list(request.hotspot_res)
        if request.random_seed is not None:
            payload["random_seed"] = request.random_seed
        response = self._call(payload, cancel=cancel)
        return self._parse(request, payload, response)

    def _parse(
        self, request: CandidateGenerationRequest, payload: dict[str, Any], response: NimResponse
    ) -> CandidateGenerationResult:
        body = response.payload
        if not isinstance(body, dict):
            raise NimResponseInvalid("RFdiffusion response is not a JSON object")
        pdb_text = body.get("output_pdb")
        if not isinstance(pdb_text, str) or not pdb_text.strip():
            raise NimResponseInvalid("RFdiffusion response has no 'output_pdb' text")
        try:
            artifact = self.store.store_text(
                pdb_text,
                fmt=ArtifactFormat.PDB,
                name="backbone",
                model_key=self.nim_key,
                nim_version=self.spec.nim_version,
                deployment=self.deployment.profile,
                request_id=response.request_id,
            )
        except ArtifactStoreError as exc:
            raise NimResponseInvalid(f"RFdiffusion output is not PDB text: {exc}") from exc

        elapsed = body.get("elapsed_ms")
        warnings = []
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            warnings.append(f"service reported {int(elapsed)} ms of inference time")
        envelope = self._envelope(response, artifacts=[artifact], warnings=warnings)
        self._record(
            envelope,
            payload,
            response,
            parameters={
                "contigs": request.contigs,
                "hotspot_res": list(request.hotspot_res),
                "diffusion_steps": request.diffusion_steps,
            },
            project_scope=request.project_scope,
        )
        return CandidateGenerationResult(
            envelope=envelope,
            backbones=[artifact],
            designs=[],
            model_key=self.nim_key,
            project_scope=request.project_scope,
        )


__all__ = ["ProteinMpnnAdapter", "RFdiffusionAdapter", "parse_mfasta", "pdb_sequence"]
