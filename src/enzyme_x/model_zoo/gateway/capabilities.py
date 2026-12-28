"""Capability-specific typed contracts for the model gateway.

Each capability has its own request and response model. They are **not**
interchangeable: an MSA request has no SMILES, a Boltz-2 complex request has no
contigs, and a ProteinMPNN request has no diffusion steps. Using one generic
JSON dict for all of them is how a payload for one NIM gets sent to another.

Every result wraps an :class:`OutputEnvelope` which records

* what kind of output it is — ``computational_prediction`` or
  ``generated_hypothesis``, never an experimental measurement;
* the model/deployment identity (NIM key, NIM version, profile, host) so a
  hosted result cannot be mistaken for a local checkpoint result;
* the request id returned by the service, and any warnings.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PROTEIN_SEQUENCE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYX]+$")
_NUCLEOTIDE_SEQUENCE = re.compile(r"^[ACGTU]+$")


class Capability(StrEnum):
    """The scientific capability a deployment provides."""

    EMBEDDING = "embedding"
    MSA = "msa"
    STRUCTURE = "structure"
    COMPLEX = "complex"
    CANDIDATE_GENERATION = "candidate_generation"
    GENOMICS = "genomics"


class EvidenceClass(StrEnum):
    """What an output *is*. There is deliberately no "measured" member."""

    COMPUTATIONAL_PREDICTION = "computational_prediction"
    GENERATED_HYPOTHESIS = "generated_hypothesis"


class GatewayRequest(BaseModel):
    """Strict base for outbound requests (NIMs reject unknown fields)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GatewayResult(BaseModel):
    """Lenient base for inbound payloads (forward-compatible, validated after)."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class ArtifactRef(GatewayResult):
    """A checksummed output file; the bytes live in the artifact store."""

    kind: str
    path: str
    media_type: str
    sha256: str
    size_bytes: int
    deployment: str
    model_key: str

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class DeploymentIdentity(GatewayResult):
    """Where a result came from — never inferred from the model name."""

    profile: str
    nim_key: str
    nim_version: str
    requested_url: str
    hosted: bool
    auth_mode: str
    endpoint_path: str
    response_checksum: str | None = None


class OutputEnvelope(GatewayResult):
    """The classification + provenance every gateway result carries."""

    evidence_class: EvidenceClass
    deployment: DeploymentIdentity
    capability: Capability
    request_id: str | None = None
    provider_request_id: str | None = None
    created_at: str
    duration_ms: int | None = None
    attempts: int = 1
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)

    @property
    def is_experimental_measurement(self) -> bool:
        """Always false: the gateway produces predictions and hypotheses only."""
        return False

    def require_classification(self) -> EvidenceClass:
        if self.evidence_class is EvidenceClass.COMPUTATIONAL_PREDICTION:
            return EvidenceClass.COMPUTATIONAL_PREDICTION
        return EvidenceClass.GENERATED_HYPOTHESIS


# ---------------------------------------------------------------------------
# embedding
# ---------------------------------------------------------------------------


class EmbeddingRequest(GatewayRequest):
    sequence: str = Field(min_length=1, max_length=1022)
    pooling: str = Field(default="mean", pattern="^(mean|cls|last)$")

    @field_validator("sequence")
    @classmethod
    def _protein(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not _PROTEIN_SEQUENCE.match(cleaned):
            raise ValueError("sequence must contain only standard amino acids (plus X)")
        return cleaned


class EmbeddingResult(GatewayResult):
    envelope: OutputEnvelope
    vector: list[float]
    residue_embeddings: list[list[float]] | None = None
    dimension: int = Field(ge=1)
    pooling: str

    @model_validator(mode="after")
    def _dimension_matches(self) -> EmbeddingResult:
        if len(self.vector) != self.dimension:
            raise ValueError("dimension does not match the embedding vector length")
        return self


# ---------------------------------------------------------------------------
# MSA
# ---------------------------------------------------------------------------


class MsaRequest(GatewayRequest):
    sequence: str = Field(min_length=1, max_length=10_240)
    databases: list[str] = Field(default_factory=lambda: ["all"])
    search_type: str = Field(default="colabfold", pattern="^(colabfold|alphafold2)$")
    e_value: float = Field(default=1e-4, gt=0.0, le=1.0)
    iterations: int = Field(default=1, ge=1, le=6)
    # MSA Search >= 2.0 requires this to equal NIM_GLOBAL_MAX_MSA_DEPTH when the
    # GPU server is enabled, so it is optional and never invented client-side.
    max_msa_sequences: int | None = Field(default=None, ge=1)
    output_alignment_formats: list[str] = Field(default_factory=lambda: ["a3m"])

    @field_validator("sequence")
    @classmethod
    def _protein(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not _PROTEIN_SEQUENCE.match(cleaned):
            raise ValueError("sequence must contain only standard amino acids (plus X)")
        return cleaned

    @field_validator("output_alignment_formats")
    @classmethod
    def _formats(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - {"a3m", "fasta"})
        if unknown:
            raise ValueError(f"unsupported alignment format(s): {unknown}")
        return value or ["a3m"]


class MsaResult(GatewayResult):
    envelope: OutputEnvelope
    alignments: dict[str, dict[str, str]] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)

    @property
    def databases(self) -> list[str]:
        return sorted(self.alignments)


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------


class StructuralTemplate(GatewayRequest):
    structure: str = Field(min_length=1)
    format: str = Field(default="cif", pattern="^(cif)$")
    name: str | None = Field(default=None, max_length=64)
    chain_id: str | None = Field(default=None, max_length=10)


class StructureMolecule(GatewayRequest):
    type: str = Field(pattern="^(protein|dna|rna)$")
    sequence: str = Field(min_length=1, max_length=4096)
    id: str | None = Field(default=None, max_length=4)
    #: database name -> A3M text (OpenFold3 documents at most three databases).
    msa: dict[str, str] | None = None
    paired_msa: dict[str, str] | None = None
    templates: list[StructuralTemplate] = Field(default_factory=list)

    @field_validator("sequence")
    @classmethod
    def _valid_alphabet(cls, value: str, info):  # noqa: ANN001 - pydantic signature
        cleaned = value.strip().upper()
        if not (_PROTEIN_SEQUENCE.match(cleaned) or _NUCLEOTIDE_SEQUENCE.match(cleaned)):
            raise ValueError(
                "sequence contains characters outside the nucleotide/amino acid alphabets"
            )
        return cleaned

    @field_validator("msa", "paired_msa")
    @classmethod
    def _max_msa_databases(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        if len(value) > 3:
            raise ValueError("OpenFold3 documents at most three MSA databases per protein")
        return value


class StructureRequest(GatewayRequest):
    molecules: list[StructureMolecule] = Field(min_length=1, max_length=4)
    input_id: str | None = Field(default=None, max_length=128)
    request_id: str | None = Field(default=None, max_length=128)
    diffusion_samples: int = Field(default=1, ge=1, le=5)
    output_format: str = Field(default="cif", pattern="^(cif|pdb)$")

    @model_validator(mode="after")
    def _single_input_group(self) -> StructureRequest:
        # OpenFold3 accepts exactly one input specification per request.
        return self


class StructureSample(GatewayResult):
    structure: str
    format: str
    confidence_score: float | None = None
    complex_plddt_score: float | None = None
    complex_pde_score: float | None = None
    ptm_score: float | None = None
    iptm_score: float | None = None


class StructureResult(GatewayResult):
    envelope: OutputEnvelope
    samples: list[StructureSample] = Field(default_factory=list)
    format: str = "cif"
    request_id: str | None = None

    @property
    def best(self) -> StructureSample | None:
        return self.samples[0] if self.samples else None


# ---------------------------------------------------------------------------
# protein complex / interaction
# ---------------------------------------------------------------------------


class ComplexPolymer(GatewayRequest):
    molecule_type: str = Field(pattern="^(protein|dna|rna)$")
    sequence: str = Field(min_length=1, max_length=4096)
    id: str | None = Field(default=None, max_length=4)
    cyclic: bool = False
    msa: dict[str, str] | None = None
    structural_templates: list[StructuralTemplate] = Field(default_factory=list)


class ComplexLigand(GatewayRequest):
    id: str | None = Field(default=None, max_length=4)
    smiles: str | None = Field(default=None, max_length=2000)
    ccd: str | None = Field(default=None, max_length=10)
    predict_affinity: bool = False

    @model_validator(mode="after")
    def _one_representation(self) -> ComplexLigand:
        if bool(self.smiles) == bool(self.ccd):
            raise ValueError("a ligand needs exactly one of 'smiles' or 'ccd'")
        return self


class ComplexRequest(GatewayRequest):
    polymers: list[ComplexPolymer] = Field(min_length=1, max_length=12)
    ligands: list[ComplexLigand] = Field(default_factory=list, max_length=20)
    recycling_steps: int = Field(default=3, ge=1, le=10)
    sampling_steps: int = Field(default=50, ge=10, le=1000)
    diffusion_samples: int = Field(default=1, ge=1, le=25)
    output_format: str = Field(default="mmcif", pattern="^mmcif$")

    @model_validator(mode="after")
    def _single_affinity_ligand(self) -> ComplexRequest:
        affinity = [ligand for ligand in self.ligands if ligand.predict_affinity]
        if len(affinity) > 1:
            raise ValueError("only one ligand per request may set predict_affinity")
        return self


class AffinityPrediction(GatewayResult):
    """A *predicted* binding affinity — never a measured IC50 or Kd."""

    affinity_pic50: float | None = None
    affinity_pred_value: float | None = None
    affinity_probability_binary: float | None = None

    @property
    def is_measured(self) -> bool:
        return False


class ComplexStructure(GatewayResult):
    structure: str
    format: str = "mmcif"
    confidence_score: float | None = None
    complex_plddt_score: float | None = None
    complex_pde_score: float | None = None
    ptm_score: float | None = None
    iptm_score: float | None = None
    ligand_iptm_score: float | None = None


class ComplexResult(GatewayResult):
    envelope: OutputEnvelope
    structures: list[ComplexStructure] = Field(default_factory=list)
    affinities: dict[str, AffinityPrediction] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    format: str = "mmcif"


# ---------------------------------------------------------------------------
# PETase-scoped candidate generation
# ---------------------------------------------------------------------------


class CandidateGenerationRequest(GatewayRequest):
    """Backbone generation restricted to the declared PET-degrading project."""

    project_scope: str = Field(min_length=1, max_length=64)
    design_rationale: str = Field(min_length=20, max_length=2000)
    target_pdb: str = Field(min_length=1)
    contigs: str = Field(min_length=1, max_length=200)
    hotspot_res: list[str] = Field(default_factory=list, max_length=64)
    diffusion_steps: int = Field(default=15, ge=1, le=50)
    random_seed: int | None = None
    num_designs: int = Field(default=1, ge=1, le=8)

    @field_validator("hotspot_res")
    @classmethod
    def _hotspot_format(cls, value: list[str]) -> list[str]:
        pattern = re.compile(r"^[A-Za-z][0-9]{1,4}$")
        bad = [item for item in value if not pattern.match(item)]
        if bad:
            raise ValueError(f"hotspot residues must look like 'A50': {bad}")
        return value


class SequenceDesignRequest(GatewayRequest):
    """Inverse folding on a supplied backbone, inside the declared PET scope."""

    project_scope: str = Field(min_length=1, max_length=64)
    design_rationale: str = Field(min_length=20, max_length=2000)
    input_pdb: str = Field(min_length=10)
    input_pdb_chains: list[str] = Field(default_factory=list, max_length=32)
    num_seq_per_target: int = Field(default=8, ge=1, le=100)
    sampling_temp: float = Field(default=0.1, ge=0.0, le=1.0)
    random_seed: int | None = None
    ca_only: bool = False

    @field_validator("input_pdb")
    @classmethod
    def _pdb_text(cls, value: str) -> str:
        if "ATOM" not in value and "HETATM" not in value:
            raise ValueError("input_pdb must contain ATOM/HETATM records")
        return value


class CandidateDesign(GatewayResult):
    sequence: str
    score: float | None = None
    notes: str | None = None

    @property
    def requires_synthesis_validation(self) -> bool:
        return True


class SequenceDesignResult(GatewayResult):
    envelope: OutputEnvelope
    designs: list[CandidateDesign] = Field(default_factory=list)
    model_key: str
    project_scope: str
    echoed_input_dropped: bool = False
    raw_fasta: ArtifactRef | None = None


class CandidateGenerationResult(GatewayResult):
    envelope: OutputEnvelope
    backbones: list[ArtifactRef] = Field(default_factory=list)
    designs: list[CandidateDesign] = Field(default_factory=list)
    model_key: str
    project_scope: str


__all__ = [
    "AffinityPrediction",
    "ArtifactRef",
    "CandidateDesign",
    "CandidateGenerationRequest",
    "CandidateGenerationResult",
    "Capability",
    "ComplexLigand",
    "ComplexPolymer",
    "ComplexRequest",
    "ComplexResult",
    "ComplexStructure",
    "DeploymentIdentity",
    "EmbeddingRequest",
    "EmbeddingResult",
    "EvidenceClass",
    "GatewayRequest",
    "GatewayResult",
    "MsaRequest",
    "MsaResult",
    "OutputEnvelope",
    "SequenceDesignRequest",
    "SequenceDesignResult",
    "StructuralTemplate",
    "StructureMolecule",
    "StructureRequest",
    "StructureResult",
    "SequenceDesignRequest",
    "SequenceDesignResult",
    "StructureSample",
]
