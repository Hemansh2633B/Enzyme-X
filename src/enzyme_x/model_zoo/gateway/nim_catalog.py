"""The verified BioNeMo NIM catalog.

One entry per NIM, written against the **version-specific official
documentation** named in ``doc_url`` on ``verified_on``. Nothing here is inferred
from a different NIM: endpoint paths, authentication format, request fields,
response fields, limits and failure modes each come from the page cited on that
entry, and anything that could not be confirmed from official documentation is
marked ``unverified`` and is refused at call time unless an operator explicitly
allows unverified endpoints.

Two facts drive the design:

* hosted and self-hosted deployments are **not** the same URL. The hosted
  service is ``https://health.api.nvidia.com/v1/biology/...`` with
  ``Authorization: Bearer <key>``; a locally-run container serves
  ``http://localhost:8000/biology/...`` (no ``/v1`` prefix for inference) and the
  documented NIMs do not require an auth header locally. Profiles exist for
  exactly this reason.
* hosted long-running calls may answer ``202`` with an ``nvcf-reqid`` and must be
  polled; the catalog records whether a NIM is documented as asynchronous so the
  transport can poll only when it has to.

NIMs whose use is not scientifically justified for this project (genomics) or
that are still research tracks without a declared scope (RFD4-Proteina) stay
``evaluated-not-integrated`` with the reason written down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from enzyme_x.model_zoo.gateway.capabilities import Capability, EvidenceClass

#: Documentation was read on this date (project-local date, UTC).
VERIFIED_ON = "2026-12-28"

#: The declared research scope that generative enzyme design must name.
PET_DEGRADATION_SCOPE = "pet_degradation"

NIM_CONTAINER_TERMS = (
    "NVIDIA NIM container distribution: NVIDIA AI Enterprise / NGC terms; "
    "container use requires accepting NVIDIA's licence and an NGC API key"
)
NIM_HOSTED_TERMS = (
    "NVIDIA-hosted endpoints (build.nvidia.com / health.api.nvidia.com) are "
    "governed by the NVIDIA API Trial Service Terms; not free at production scale"
)
WEIGHTS_UNVERIFIED = (
    "Upstream model-weight licence not re-verified for this NIM on the "
    "verification date; the NIM container terms govern distribution. Verify the "
    "exact model card before commercial use."
)


@dataclass(frozen=True)
class NimLimits:
    """Hard limits stated in the NIM documentation."""

    max_sequence_length: int | None = None
    max_polymers: int | None = None
    max_ligands: int | None = None
    max_molecules: int | None = None
    max_msa_sequences: int | None = None
    max_num_seq_per_target: int | None = None
    max_diffusion_samples: int | None = None
    other: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_sequence_length": self.max_sequence_length,
            "max_polymers": self.max_polymers,
            "max_ligands": self.max_ligands,
            "max_molecules": self.max_molecules,
            "max_msa_sequences": self.max_msa_sequences,
            "max_num_seq_per_target": self.max_num_seq_per_target,
            "max_diffusion_samples": self.max_diffusion_samples,
            "other": list(self.other),
        }


@dataclass(frozen=True)
class NimSpec:
    """Everything an operator (or a routing decision) needs to know about a NIM."""

    key: str
    display_name: str
    capability: Capability
    nim_version: str
    container: str
    endpoint_path: str
    doc_url: str
    request_fields: tuple[str, ...]
    response_fields: tuple[str, ...]
    accepted_inputs: tuple[str, ...]
    output_formats: tuple[str, ...]
    limits: NimLimits
    failure_modes: tuple[str, ...]
    evidence_class: EvidenceClass
    health_path: str = "/v1/health/ready"
    health_expected: dict[str, Any] = field(default_factory=lambda: {"status": "ready"})
    method: str = "POST"
    auth_local: str = "none"
    auth_hosted: str = "bearer"
    content_type: str = "application/json"
    hosted_available: bool = True
    hosted_path_prefix: str = "/v1"
    async_capable: bool = False
    integrated: bool = True
    blocked_reason: str | None = None
    scope: str | None = None
    requires_gpu: bool = True
    gpu_vram_gb: float | None = None
    gated: bool = True
    licence_status: str = "unverified"
    service_terms: str = NIM_CONTAINER_TERMS
    weights_licence: str = WEIGHTS_UNVERIFIED
    verification: str = "verified_docs"
    verified_on: str = VERIFIED_ON
    notes: tuple[str, ...] = ()

    # -- derived ------------------------------------------------------------

    @property
    def hosted_endpoint_path(self) -> str:
        return f"{self.hosted_path_prefix}{self.endpoint_path}"

    @property
    def is_async(self) -> bool:
        return self.async_capable

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "capability": self.capability.value,
            "nim_version": self.nim_version,
            "container": self.container,
            "endpoint_path": self.endpoint_path,
            "hosted_endpoint_path": self.hosted_endpoint_path,
            "health_path": self.health_path,
            "health_expected": self.health_expected,
            "method": self.method,
            "auth_local": self.auth_local,
            "auth_hosted": self.auth_hosted,
            "content_type": self.content_type,
            "hosted_available": self.hosted_available,
            "async_capable": self.async_capable,
            "integrated": self.integrated,
            "blocked_reason": self.blocked_reason,
            "scope": self.scope,
            "requires_gpu": self.requires_gpu,
            "gpu_vram_gb": self.gpu_vram_gb,
            "gated": self.gated,
            "licence_status": self.licence_status,
            "service_terms": self.service_terms,
            "weights_licence": self.weights_licence,
            "verification": self.verification,
            "verified_on": self.verified_on,
            "doc_url": self.doc_url,
            "request_fields": list(self.request_fields),
            "response_fields": list(self.response_fields),
            "accepted_inputs": list(self.accepted_inputs),
            "output_formats": list(self.output_formats),
            "limits": self.limits.to_dict(),
            "failure_modes": list(self.failure_modes),
            "evidence_class": self.evidence_class.value,
            "notes": list(self.notes),
        }


_MSA_SEARCH = NimSpec(
    key="nim-msa-search",
    display_name="BioNeMo NIM for MSA Search",
    capability=Capability.MSA,
    nim_version="2.6.0",
    container="nvcr.io/nim/colabfold/msa-search:2",
    endpoint_path="/biology/colabfold/msa-search/predict",
    doc_url="https://docs.nvidia.com/nim/bionemo/msa-search/api-reference",
    request_fields=(
        "sequence",
        "databases",
        "search_type",
        "e_value",
        "iterations",
        "max_msa_sequences",
        "output_alignment_formats",
    ),
    response_fields=("alignments", "metrics"),
    accepted_inputs=("protein_sequence_string", "database_names"),
    output_formats=("a3m", "fasta"),
    limits=NimLimits(
        max_sequence_length=10_240,
        max_msa_sequences=500,
        other=(
            "max_msa_sequences must equal NIM_GLOBAL_MAX_MSA_DEPTH when the GPU server "
            "is enabled (default 500)",
            "iterations is fixed at 3 for search_type=colabfold",
            "paired search accepts up to NIM_MSA_API_MAX_CHAINS (default 20) chains",
        ),
    ),
    failure_modes=(
        "400/422 when the sequence contains non-standard residues beyond X",
        "400 when max_msa_sequences differs from NIM_GLOBAL_MAX_MSA_DEPTH (GPU server on)",
        "503 while databases are still loading",
    ),
    evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
    gpu_vram_gb=24.0,
    async_capable=True,
    notes=(
        "Database profile decides storage: 'databases:uniref30' ~500 GB, "
        "'databases:all' ~1.2 TB (release notes for 2.x).",
        "Batch input requires NIM_EXPERIMENTAL=1; alignment payload may then be a "
        "file:// reference instead of inline text.",
    ),
)

_OPENFOLD2 = NimSpec(
    key="nim-openfold2",
    display_name="BioNeMo NIM for OpenFold2",
    capability=Capability.STRUCTURE,
    nim_version="2.6.0",
    container="nvcr.io/nim/openfold/openfold2",
    endpoint_path="/biology/openfold/openfold2/predict-structure-from-msa-and-template",
    doc_url="https://docs.nvidia.com/nim/bionemo/openfold2/2.6.0/api-reference.html",
    request_fields=(
        "sequence",
        "input_id",
        "alignments",
        "selected_models",
        "use_templates",
        "explicit_templates",
    ),
    response_fields=(
        "structures_in_ranked_order",
        "input_id",
        "metrics",
        "of2_nim_handled_error_message",
    ),
    accepted_inputs=("protein_sequence", "a3m_alignment", "mmcif_templates"),
    output_formats=("pdb", "mmcif"),
    limits=NimLimits(
        max_sequence_length=4096,
        other=("selected_models defaults to 5 models; templates require mmCIF from 2.0.0",),
    ),
    failure_modes=(
        "422 when the sequence is missing or malformed",
        "structured error in of2_nim_handled_error_message on handled failures",
        "5xx while the model is still loading",
    ),
    evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
    health_path="/v1/health/ready",
    gpu_vram_gb=48.0,
    async_capable=True,
    notes=(
        "Documented management endpoints: /v1/health/live, /v1/health/ready, "
        "/v2/health/ready, /v1/metadata, /v1/manifest, /v1/license, /v1/metrics.",
        "Self-hosted OpenFold2 documents that no auth header is needed for inference; "
        "the NGC key is only needed to pull the container.",
    ),
)

_OPENFOLD3 = NimSpec(
    key="nim-openfold3",
    display_name="BioNeMo NIM for OpenFold3",
    capability=Capability.STRUCTURE,
    nim_version="1.7.0",
    container="nvcr.io/nim/openfold/openfold3",
    endpoint_path="/biology/openfold/openfold3/predict",
    doc_url="https://docs.nvidia.com/nim/bionemo/openfold3/example-requests",
    request_fields=(
        "request_id",
        "inputs[].input_id",
        "inputs[].molecules",
        "inputs[].diffusion_samples",
        "inputs[].output_format",
    ),
    response_fields=(
        "request_id",
        "outputs[].input_id",
        "outputs[].structures_with_scores[]",
        "outputs[].runtime_metrics",
    ),
    accepted_inputs=(
        "protein_dna_rna_sequences",
        "a3m_or_csv_msa",
        "cif_templates",
        "ligand_ccd_or_smiles",
    ),
    output_formats=("cif", "pdb"),
    limits=NimLimits(
        max_sequence_length=4096,
        max_molecules=4,
        max_diffusion_samples=5,
        other=(
            "exactly one input specification per request",
            "at most 3 MSA databases per protein",
            "MSA format names must be lowercase 'a3m' or 'csv'",
            "first MSA row must equal the input sequence",
            "PDB output supports single-character chain ids only",
        ),
    ),
    failure_modes=(
        "422 for an invalid molecule type, missing MSA or uppercase MSA format name",
        "422 when more than one input specification is sent",
    ),
    evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
    async_capable=True,
    requires_gpu=True,
    gpu_vram_gb=48.0,
    notes=(
        "Per-structure scores: confidence_score, complex_plddt_score, "
        "complex_pde_score, ptm_score, iptm_score.",
    ),
)

_BOLTZ2 = NimSpec(
    key="nim-boltz2",
    display_name="BioNeMo NIM for Boltz-2",
    capability=Capability.COMPLEX,
    nim_version="1.10.0",
    container="nvcr.io/nim/mit/boltz2",
    endpoint_path="/biology/mit/boltz2/predict",
    doc_url="https://docs.nvidia.com/nim/bionemo/boltz2/inference",
    request_fields=(
        "polymers",
        "ligands",
        "constraints",
        "recycling_steps",
        "sampling_steps",
        "diffusion_samples",
        "step_scale",
        "without_potentials",
        "output_format",
        "write_full_pae",
        "write_full_pde",
        "concatenate_msas",
    ),
    response_fields=(
        "structures",
        "confidence_scores",
        "ptm_scores",
        "iptm_scores",
        "ligand_iptm_scores",
        "protein_iptm_scores",
        "complex_plddt_scores",
        "complex_pde_scores",
        "affinities",
        "metrics",
    ),
    accepted_inputs=(
        "protein_dna_rna_sequences",
        "smiles",
        "ccd_codes",
        "a3m_msa",
        "cif_pdb_templates",
    ),
    output_formats=("mmcif",),
    limits=NimLimits(
        max_sequence_length=4096,
        max_polymers=12,
        max_ligands=20,
        max_msa_sequences=4096,
        max_diffusion_samples=25,
        other=(
            "only one ligand per request may set predict_affinity",
            "output_format is currently mmcif only",
            "NIM_MAX_POLYMER_INPUTS/NIM_MAX_LIGAND_INPUTS/NIM_MAX_POLYMER_LENGTH are "
            "container overrides with the defaults above",
        ),
    ),
    failure_modes=(
        "422 for unknown request fields (the schema forbids additional properties)",
        "422 for multiple affinity ligands or duplicate CCD/SMILES with affinity on",
        'errors are returned as {"error": "<message>"} rather than a detail array',
        "5xx when the container is saturated; admission control queues predict calls",
    ),
    evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
    async_capable=True,
    gpu_vram_gb=32.0,
    notes=(
        "affinity_pic50 / affinity_pred_value are *predicted* affinities; they are "
        "never measured IC50 values.",
        "write_full_pae/write_full_pde write .npz matrices to NIM_OUTPUT_PATH; they are "
        "not returned in JSON.",
    ),
)

_PROTEINMPNN = NimSpec(
    key="nim-proteinmpnn",
    display_name="BioNeMo NIM for ProteinMPNN",
    capability=Capability.CANDIDATE_GENERATION,
    nim_version="1.2.0",
    container="nvcr.io/nim/ipd/proteinmpnn",
    endpoint_path="/biology/ipd/proteinmpnn/predict",
    doc_url="https://docs.nvidia.com/nim/bionemo/proteinmpnn/endpoints",
    request_fields=(
        "input_pdb",
        "input_pdb_asset",
        "input_pdb_chains",
        "ca_only",
        "use_soluble_model",
        "random_seed",
        "num_seq_per_target",
        "sampling_temp",
        "fixed_positions_jsonl",
        "omit_AAs",
        "bias_AA_jsonl",
        "tied_positions_jsonl",
    ),
    response_fields=("mfasta", "scores", "probs"),
    accepted_inputs=("pdb_backbone", "nvcf_asset_id"),
    output_formats=("fasta",),
    limits=NimLimits(
        max_num_seq_per_target=100,
        other=(
            "sampling_temp is a list, even for a single value",
            "fixed_positions_jsonl is 1-indexed relative to the new sequence",
        ),
    ),
    failure_modes=(
        "422 for an empty or unparsable input_pdb",
        "empty mfasta when num_seq_per_target is 0",
        "the first mfasta record echoes the input backbone, not a design",
    ),
    evidence_class=EvidenceClass.GENERATED_HYPOTHESIS,
    scope=PET_DEGRADATION_SCOPE,
    gpu_vram_gb=8.0,
    async_capable=True,
    notes=(
        "Container is documented as ready for commercial or non-commercial use; the "
        "inverse-folding output is a hypothesis that still needs fold-back validation.",
    ),
)

_RFDIFFUSION = NimSpec(
    key="nim-rfdiffusion",
    display_name="BioNeMo NIM for RFdiffusion",
    capability=Capability.CANDIDATE_GENERATION,
    nim_version="2.3.0",
    container="nvcr.io/nim/ipd/rfdiffusion:2",
    endpoint_path="/biology/ipd/rfdiffusion/generate",
    doc_url="https://docs.nvidia.com/nim/bionemo/rfdiffusion/endpoints",
    request_fields=(
        "input_pdb",
        "input_pdb_asset",
        "contigs",
        "hotspot_res",
        "diffusion_steps",
        "random_seed",
    ),
    response_fields=("output_pdb", "elapsed_ms"),
    accepted_inputs=("pdb_backbone", "contig_dsl", "hotspot_residues"),
    output_formats=("pdb",),
    limits=NimLimits(
        other=(
            "diffusion_steps range 1-50 (default 50 in the docs, 15 in the quickstart)",
            "contigs is a required domain-specific language string",
        ),
    ),
    failure_modes=(
        "422 when contigs is missing or malformed",
        "400 when hotspot residues do not exist in the input structure",
    ),
    evidence_class=EvidenceClass.GENERATED_HYPOTHESIS,
    # Generative backbone design is only enabled inside the declared PET scope.
    scope=PET_DEGRADATION_SCOPE,
    gpu_vram_gb=24.0,
    async_capable=True,
    notes=(
        "Chained after this NIM, ProteinMPNN designs sequences for the generated "
        "backbone; every artefact remains a hypothesis and is never synthesis-ready.",
    ),
)

_ESM2_NIM = NimSpec(
    key="bionemo-esm2",
    display_name="BioNeMo ESM-2 NIM (embeddings)",
    capability=Capability.EMBEDDING,
    nim_version="unverified-current",
    container="nvcr.io/nim/bionemo/esm2 (deployment-specific tag)",
    endpoint_path="/esm2/embeddings",
    doc_url="https://docs.nvidia.com/bionemo-framework/latest/models/ESM-2/",
    request_fields=("sequence",),
    response_fields=("embedding", "embeddings", "result", "data"),
    accepted_inputs=("protein_sequence_string",),
    output_formats=("json", "npz"),
    limits=NimLimits(
        max_sequence_length=1022,
        other=("sequences longer than 1022 residues are truncated by the model",),
    ),
    failure_modes=(
        "404/410 when a hosted ESM-2 endpoint has been retired",
        "422 for a sequence outside the 20 standard amino acids",
    ),
    evidence_class=EvidenceClass.COMPUTATIONAL_PREDICTION,
    hosted_available=False,
    verification="unverified_current",
    licence_status="unverified",
    gpu_vram_gb=16.0,
    notes=(
        "This is the pre-existing Enzyme-X provider path, kept for deployments that "
        "already run it. The current NIM documentation set does not document this "
        "endpoint, and a third-party tool report states the hosted ESM2-650m endpoint "
        "was retired on 2026-08-25 (HTTP 410). Local ESM-2/ESMC adapters remain the "
        "default embedding path; this spec is refused unless an operator explicitly "
        "allows unverified endpoints.",
    ),
)

_EVO2 = NimSpec(
    key="nim-evo2",
    display_name="BioNeMo NIM for Evo 2 (genomics)",
    capability=Capability.GENOMICS,
    nim_version="2.2.0",
    container="nvcr.io/nim/arc/evo2",
    endpoint_path="/biology/arc/evo2/generate",
    doc_url="https://docs.nvidia.com/nim/bionemo/evo2/endpoints",
    request_fields=("sequence", "num_tokens", "top_k", "top_p", "random_seed"),
    response_fields=("sequence", "sampled_probs", "elapsed_ms"),
    accepted_inputs=("dna_sequence",),
    output_formats=("json",),
    limits=NimLimits(other=("DNA alphabet",)),
    failure_modes=("422 for a non-DNA sequence",),
    evidence_class=EvidenceClass.GENERATED_HYPOTHESIS,
    integrated=False,
    blocked_reason=(
        "No documented PET-degradation research use case: this project's questions are "
        "protein-level (PETase backbone/sequence and PET-oligomer binding), so a genomic "
        "generative model has no grounded role yet. Documented and deliberately not wired."
    ),
    notes=(
        "Would be integrated only with a written PET-degradation use case (for example a "
        "PETase gene-cluster or host-strain question) and a review of the Evo 2 model card.",
    ),
)

_RFD4 = NimSpec(
    key="nim-rfd4-proteina",
    display_name="BioNeMo NIM for RFD4-Proteina",
    capability=Capability.CANDIDATE_GENERATION,
    nim_version="1.0.0",
    container="nvcr.io/nim/ipd/rfd4-proteina",
    endpoint_path="/biology/ipd/rfd4-proteina/generative",
    doc_url=(
        "https://docs.nvidia.com/nim/bionemo/rfd4-proteina/api-reference/"
        "generate-rfd-4-proteina-designs"
    ),
    request_fields=("task", "input", "sampling", "partial", "search", "metrics", "output"),
    response_fields=("designs", "model", "runtime", "schedule", "duration_ms", "warnings"),
    accepted_inputs=("multi_dialect_design_inputs",),
    output_formats=("json",),
    limits=NimLimits(other=("design count equals num_replicates for plain sampling",)),
    failure_modes=("400 bad request", "413 content too large", "504 gateway timeout"),
    evidence_class=EvidenceClass.GENERATED_HYPOTHESIS,
    integrated=False,
    blocked_reason=(
        "Research track without a justified PET-degrading-enzyme workflow: reward-guided "
        "generative search needs an evaluated objective function this project does not "
        "have. Use ProteinMPNN/RFdiffusion inside the declared PET scope instead."
    ),
    notes=(
        "Documented response includes aggregated in-silico success rates. Those are "
        "simulation metrics and must never be reported as measured activity.",
    ),
)


NIM_CATALOG: dict[str, NimSpec] = {
    spec.key: spec
    for spec in (
        _ESM2_NIM,
        _MSA_SEARCH,
        _OPENFOLD2,
        _OPENFOLD3,
        _BOLTZ2,
        _PROTEINMPNN,
        _RFDIFFUSION,
        _EVO2,
        _RFD4,
    )
}


def get_nim_spec(key: str) -> NimSpec:
    """Look up one spec; unknown keys are a hard error (no silent fallback)."""
    spec = NIM_CATALOG.get(key)
    if spec is None:
        raise KeyError(f"unknown NIM {key!r}; known: {sorted(NIM_CATALOG)}")
    return spec


def list_nim_specs(
    *, capability: Capability | None = None, integrated: bool | None = None
) -> list[NimSpec]:
    specs = list(NIM_CATALOG.values())
    if capability is not None:
        specs = [spec for spec in specs if spec.capability is capability]
    if integrated is not None:
        specs = [spec for spec in specs if spec.integrated is integrated]
    return sorted(specs, key=lambda spec: spec.key)


def supported_nims(capability: Capability | None = None) -> list[NimSpec]:
    return [
        spec
        for spec in list_nim_specs(capability=capability, integrated=True)
        if spec.verification == "verified_docs"
    ]


def blocked_nims() -> list[NimSpec]:
    return [spec for spec in list_nim_specs() if not spec.integrated]


def catalog_manifest() -> dict[str, Any]:
    """Secret-free catalog dump for the CLI, docs and `doctor`-style checks."""
    return {
        "verified_on": VERIFIED_ON,
        "pet_degradation_scope": PET_DEGRADATION_SCOPE,
        "nims": [spec.to_dict() for spec in list_nim_specs()],
        "summary": {
            "total": len(NIM_CATALOG),
            "integrated": len(list_nim_specs(integrated=True)),
            "evaluated_not_integrated": len(blocked_nims()),
            "verified_docs": len(
                [s for s in NIM_CATALOG.values() if s.verification == "verified_docs"]
            ),
            "unverified": len(
                [s for s in NIM_CATALOG.values() if s.verification != "verified_docs"]
            ),
        },
    }


__all__ = [
    "NIM_CATALOG",
    "NIM_CONTAINER_TERMS",
    "NIM_HOSTED_TERMS",
    "PET_DEGRADATION_SCOPE",
    "VERIFIED_ON",
    "WEIGHTS_UNVERIFIED",
    "NimLimits",
    "NimSpec",
    "blocked_nims",
    "catalog_manifest",
    "get_nim_spec",
    "list_nim_specs",
    "supported_nims",
]
