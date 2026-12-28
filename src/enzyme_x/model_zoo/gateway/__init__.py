"""Production model gateway: BioNeMo NIMs and local scientific models.

The gateway is the one place where Enzyme-X decides **which** implementation of
a scientific capability to run and **how** to talk to a remote NIM when that is
the answer. It is deliberately split by capability — embedding, MSA, structure,
complex/interaction, PETase-scoped candidate generation — instead of a single
generic "POST some JSON to a model" helper, because the NIMs have genuinely
different request and response schemas and guessing between them is how silent
scientific errors happen.

Layers:

``capabilities``
    Capability enum plus typed request/response models and the output envelope
    that classifies every result as ``computational_prediction`` or
    ``generated_hypothesis``.
``nim_catalog``
    One verified entry per NIM: version, endpoint, auth format, schemas,
    accepted file formats, health path, limits, failure modes, licence/terms
    status and the documentation URL + date the entry was checked against.
``deployments``
    Self-hosted and hosted profiles, configured separately, with endpoints and
    secret **names** (never values) coming from the environment at call time.
``transport``
    HTTP with auth injection, request ids, retries, timeouts, cancellation and
    the NVCF async poll pattern for hosted long-running jobs.
``artifacts``
    Checksummed binary/text outputs (CIF/PDB/FASTA/A3M/JSON) plus a structured
    execution record, so a remote result can never be confused with a local
    checkpoint result.
``router``
    Policy-aware routing between local adapters and NIM deployments with the
    reasons written down.
``licensing``
    Licence/access gate over the model registry: conflicting or unresolved
    terms block use unless policy explicitly permits it.
``adapters``
    One typed adapter per capability, each validated against its NIM schema.

Nothing here promotes a prediction to evidence: outputs are predictions and
hypotheses, and they never create experimental labels.
"""

from enzyme_x.model_zoo.gateway.adapters import (
    ADAPTERS,
    Boltz2Adapter,
    EmbeddingNimAdapter,
    MsaSearchAdapter,
    NimAdapter,
    OpenFold2Adapter,
    OpenFold3Adapter,
    ProteinMpnnAdapter,
    RFdiffusionAdapter,
    adapter_names,
    create_nim_adapter,
    describe_adapters,
)
from enzyme_x.model_zoo.gateway.artifacts import (
    ArtifactFormat,
    ArtifactStore,
    ModelExecutionRecord,
    default_artifact_store,
)
from enzyme_x.model_zoo.gateway.capabilities import (
    AffinityPrediction,
    ArtifactRef,
    CandidateDesign,
    CandidateGenerationRequest,
    CandidateGenerationResult,
    Capability,
    ComplexLigand,
    ComplexPolymer,
    ComplexRequest,
    ComplexResult,
    ComplexStructure,
    DeploymentIdentity,
    EmbeddingRequest,
    EmbeddingResult,
    EvidenceClass,
    MsaRequest,
    MsaResult,
    OutputEnvelope,
    SequenceDesignRequest,
    SequenceDesignResult,
    StructureMolecule,
    StructureRequest,
    StructureResult,
    StructureSample,
)
from enzyme_x.model_zoo.gateway.deployments import (
    DeploymentRegistry,
    DeploymentState,
    NimDeployment,
    NimHealth,
)
from enzyme_x.model_zoo.gateway.errors import (
    GatewayError,
    NimAuthFailed,
    NimCancelled,
    NimLicenceBlocked,
    NimNotConfigured,
    NimRequestInvalid,
    NimResponseInvalid,
    NimScopeBlocked,
    NimTimeout,
    NimUnavailable,
    RoutingError,
)
from enzyme_x.model_zoo.gateway.licensing import (
    LicenceDecision,
    LicenceRecord,
    LicenceStatus,
    evaluate_licence,
    licence_record,
    licence_register,
)
from enzyme_x.model_zoo.gateway.nim_catalog import (
    NIM_CATALOG,
    PET_DEGRADATION_SCOPE,
    NimSpec,
    blocked_nims,
    catalog_manifest,
    get_nim_spec,
    list_nim_specs,
    supported_nims,
)
from enzyme_x.model_zoo.gateway.router import (
    Candidate,
    Locality,
    Preference,
    RouteDecision,
    RoutePolicy,
    Router,
    RouteRequest,
    nim_candidates,
)
from enzyme_x.model_zoo.gateway.service import ModelGateway, require_configured
from enzyme_x.model_zoo.gateway.transport import NimResponse, NimTransport, TransportConfig

__all__ = [
    "ADAPTERS",
    "AffinityPrediction",
    "ArtifactFormat",
    "ArtifactRef",
    "ArtifactStore",
    "Boltz2Adapter",
    "Candidate",
    "CandidateDesign",
    "Capability",
    "CandidateGenerationRequest",
    "ComplexLigand",
    "ComplexPolymer",
    "CandidateGenerationResult",
    "ComplexRequest",
    "ComplexResult",
    "ComplexStructure",
    "DeploymentIdentity",
    "DeploymentRegistry",
    "DeploymentState",
    "EmbeddingNimAdapter",
    "EmbeddingRequest",
    "EmbeddingResult",
    "EvidenceClass",
    "GatewayError",
    "LicenceDecision",
    "LicenceRecord",
    "LicenceStatus",
    "Locality",
    "ModelExecutionRecord",
    "ModelGateway",
    "NIM_CATALOG",
    "MsaRequest",
    "MsaResult",
    "MsaSearchAdapter",
    "NimAdapter",
    "NimAuthFailed",
    "NimCancelled",
    "NimDeployment",
    "NimHealth",
    "NimResponse",
    "NimSpec",
    "NimTransport",
    "OpenFold2Adapter",
    "OpenFold3Adapter",
    "PET_DEGRADATION_SCOPE",
    "Preference",
    "ProteinMpnnAdapter",
    "RFdiffusionAdapter",
    "RouteDecision",
    "RoutePolicy",
    "RouteRequest",
    "Router",
    "TransportConfig",
    "NimLicenceBlocked",
    "NimNotConfigured",
    "NimRequestInvalid",
    "NimResponseInvalid",
    "NimScopeBlocked",
    "NimTimeout",
    "NimUnavailable",
    "OutputEnvelope",
    "RoutingError",
    "SequenceDesignRequest",
    "SequenceDesignResult",
    "StructureMolecule",
    "StructureRequest",
    "StructureResult",
    "StructureSample",
    "adapter_names",
    "blocked_nims",
    "catalog_manifest",
    "create_nim_adapter",
    "default_artifact_store",
    "describe_adapters",
    "evaluate_licence",
    "get_nim_spec",
    "licence_record",
    "licence_register",
    "list_nim_specs",
    "nim_candidates",
    "require_configured",
    "supported_nims",
]
