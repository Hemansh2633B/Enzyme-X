"""Registered workload definitions and fixed-argument command builders.

An agent may pick a workload and supply values for its declared parameters. It may
not supply a command. Each definition names the existing Enzyme-X entry point it
binds to (a CLI command or a registered MCP tool invoked through ``mcp call``), the
parameters it accepts *with their bounds*, the resources it needs, the software it
expects, the artifacts it reads and the outputs it promises.

Three properties are deliberate:

* **No shell.** Commands are lists of arguments handed to ``subprocess`` without a
  shell, and string parameters are rejected if they start with ``-``, contain a
  newline or NUL, or exceed the declared length — a value cannot become a flag.
* **No invented capability.** A definition declares ``supports_checkpoint`` only
  where the entry point really is resumable (the embedding shard worker), and
  ``multi_gpu`` is ``False`` everywhere because one registered task is one process on
  at most one GPU. Item-level fan-out across GPUs exists in the resource planner as
  *separate* per-GPU tasks; splitting one model across GPUs (tensor/pipeline
  parallelism), DDP/FSDP training and multi-node execution are not implemented.
* **No silent science.** Interaction and structure workloads are labelled
  predictions; sequence search uses the protein-operations MMseqs2 path with its
  configured thresholds rather than a private copy.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from enzyme_x.hpc.tasks import ResourceRequest

WORKLOAD_DEFINITION_VERSION = "1.0.0"
MAX_STRING_PARAM = 200
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.:+/@=, -]+$")


class HpcOperationError(Exception):
    """Base class for a refused HPC operation."""

    reason = "hpc_refused"


class UnknownWorkloadError(HpcOperationError):
    """The requested workload is not registered."""

    reason = "unknown_workload"


class InvalidWorkloadParameters(HpcOperationError):
    """A parameter is missing, out of bounds, or not declared by the workload."""

    reason = "invalid_parameters"


class UnsafeParameterError(InvalidWorkloadParameters):
    """A parameter value could be read as a flag or smuggle control characters."""

    reason = "unsafe_parameter"


class BudgetDenied(HpcOperationError):
    """Submitting would exceed the configured per-user/per-session budget."""

    reason = "budget_denied"


class ApprovalRequired(HpcOperationError):
    """The workload is expensive or queue-submitting and needs a human approval."""

    reason = "approval_required"


class RemoteNotConfigured(HpcOperationError):
    """No remote executor is configured for the requested target."""

    reason = "remote_not_configured"


class CheckpointUnsupported(HpcOperationError):
    """The workload cannot resume safely, so resume is refused."""

    reason = "checkpoint_unsupported"


class ArtifactNotFound(HpcOperationError):
    """The requested artifact is not part of this job's outputs."""

    reason = "artifact_not_found"


class ArtifactChecksumMismatch(HpcOperationError):
    """An artifact's bytes do not match the recorded checksum."""

    reason = "artifact_checksum_mismatch"


class WorkloadKind(StrEnum):
    """The eight workload classes an agent may declare."""

    EMBEDDINGS = "embeddings"
    SEQUENCE_SEARCH = "sequence_search"
    STRUCTURE_PREDICTION = "structure_prediction"
    INTERACTION_MODELLING = "interaction_modelling"
    FEATURE_EXTRACTION = "feature_extraction"
    REGRESSION = "regression"
    HYPERPARAMETER_OPTIMISATION = "hyperparameter_optimisation"
    BATCH_ANALYSIS = "batch_analysis"


class ParamKind(StrEnum):
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    ENUM = "enum"


@dataclass(frozen=True)
class WorkloadParam:
    """One declared parameter, with the bounds that make it safe to pass through."""

    name: str
    kind: ParamKind
    description: str
    required: bool = False
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()

    def describe(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind.value,
            "description": self.description,
            "required": self.required,
        }
        if self.default is not None:
            payload["default"] = self.default
        if self.minimum is not None:
            payload["minimum"] = self.minimum
        if self.maximum is not None:
            payload["maximum"] = self.maximum
        if self.choices:
            payload["choices"] = list(self.choices)
        return payload


@dataclass(frozen=True)
class SoftwareEnvironment:
    """What must exist on the node, and which environment keys may pass through.

    ``executables``/``python_packages`` are *required*: without them the workload cannot
    run. ``optional_executables``/``optional_python_packages`` only widen the result when
    present, and their absence is reported rather than treated as a failure.
    """

    executables: tuple[str, ...] = ()
    python_packages: tuple[str, ...] = ()
    optional_executables: tuple[str, ...] = ()
    optional_python_packages: tuple[str, ...] = ()
    env_allowlist: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class EstimateProfile:
    """Per-workload cost model inputs (all heuristics, labelled as such).

    ``base_seconds`` is fixed overhead, ``seconds_per_item`` scales with items and
    ``seconds_per_residue`` scales with sequence length. Memory and storage follow
    the same pattern. These are planning numbers, not promises: a run's recorded
    runtime is the authority afterwards.
    """

    base_seconds: float = 60.0
    seconds_per_item: float = 1.0
    seconds_per_residue: float = 0.0
    base_ram_mb: int = 1024
    ram_mb_per_item: int = 16
    ram_mb_per_residue: float = 0.0
    storage_bytes_per_item: int = 1_000_000
    storage_base_bytes: int = 1_000_000
    gpu_scaled: bool = True
    default_batch_size: int = 8


CommandBuilder = Callable[[Mapping[str, Any]], list[str]]


@dataclass(frozen=True)
class WorkloadDefinition:
    """One registered way to spend compute, and the contract around it."""

    key: str
    kind: WorkloadKind
    task_type: str
    title: str
    description: str
    builder: CommandBuilder
    params: tuple[WorkloadParam, ...] = ()
    default_resources: ResourceRequest = field(default_factory=ResourceRequest)
    estimate_profile: EstimateProfile = field(default_factory=EstimateProfile)
    software: SoftwareEnvironment = field(default_factory=SoftwareEnvironment)
    input_kinds: tuple[str, ...] = ("none",)
    output_expectations: tuple[str, ...] = ("stdout/stderr logs", "artifact manifest")
    supports_checkpoint: bool = False
    multi_gpu: bool = False
    evidence_class: str = "computational"
    limitations: tuple[str, ...] = ()
    gpu_required: bool = False

    def describe(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind.value,
            "task_type": self.task_type,
            "title": self.title,
            "description": self.description,
            "parameters": [param.describe() for param in self.params],
            "default_resources": self.default_resources.as_dict(),
            "software_environment": {
                "executables": list(self.software.executables),
                "python_packages": list(self.software.python_packages),
                "optional_executables": list(self.software.optional_executables),
                "optional_python_packages": list(self.software.optional_python_packages),
                "env_allowlist": list(self.software.env_allowlist),
                "notes": self.software.notes,
            },
            "input_kinds": list(self.input_kinds),
            "output_expectations": list(self.output_expectations),
            "supports_checkpoint": self.supports_checkpoint,
            "multi_gpu": self.multi_gpu,
            "gpus_per_task": 1,
            "gpu_required": self.gpu_required,
            "evidence_class": self.evidence_class,
            "limitations": list(self.limitations),
            "version": WORKLOAD_DEFINITION_VERSION,
        }


# ---------------------------------------------------------------------------
# parameter validation
# ---------------------------------------------------------------------------


def _reject_unsafe(name: str, value: str) -> str:
    if "\n" in value or "\r" in value or "\x00" in value:
        raise UnsafeParameterError(f"parameter {name!r} contains control characters")
    if value.startswith("-"):
        raise UnsafeParameterError(
            f"parameter {name!r} must not start with '-': a value cannot become a flag"
        )
    if len(value) > MAX_STRING_PARAM:
        raise UnsafeParameterError(
            f"parameter {name!r} is longer than {MAX_STRING_PARAM} characters"
        )
    return value


def _coerce(name: str, kind: ParamKind, value: Any) -> Any:
    try:
        if kind is ParamKind.INTEGER:
            if isinstance(value, bool):
                raise TypeError("boolean given for an integer parameter")
            return int(value)
        if kind is ParamKind.FLOAT:
            if isinstance(value, bool):
                raise TypeError("boolean given for a float parameter")
            return float(value)
        if kind is ParamKind.BOOLEAN:
            if isinstance(value, bool):
                return value
            text = str(value).strip().lower()
            if text in {"true", "1", "yes"}:
                return True
            if text in {"false", "0", "no"}:
                return False
            raise TypeError(f"cannot read {value!r} as a boolean")
        if kind is ParamKind.ENUM:
            return _reject_unsafe(name, str(value))
        return _reject_unsafe(name, str(value))
    except (TypeError, ValueError) as exc:
        raise InvalidWorkloadParameters(f"parameter {name!r}: {exc}") from exc


def validate_params(
    definition: WorkloadDefinition, params: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Resolve declared defaults and reject anything the definition does not allow."""
    supplied = dict(params or {})
    declared = {param.name: param for param in definition.params}
    unknown = sorted(set(supplied) - set(declared))
    if unknown:
        raise InvalidWorkloadParameters(
            f"workload {definition.key!r} does not accept {unknown}; allowed: {sorted(declared)}"
        )
    resolved: dict[str, Any] = {}
    for param in definition.params:
        if param.name in supplied and supplied[param.name] is not None:
            value = _coerce(param.name, param.kind, supplied[param.name])
        elif param.default is not None:
            value = param.default
        elif param.required:
            raise InvalidWorkloadParameters(
                f"workload {definition.key!r} requires parameter {param.name!r}"
            )
        else:
            continue
        if param.kind is ParamKind.STRING and not _SAFE_TOKEN.match(str(value)):
            raise UnsafeParameterError(
                f"parameter {param.name!r} contains characters outside the allowed set"
            )
        if param.kind in {ParamKind.INTEGER, ParamKind.FLOAT}:
            if param.minimum is not None and float(value) < float(param.minimum):
                raise InvalidWorkloadParameters(
                    f"parameter {param.name!r}={value} is below the minimum {param.minimum}"
                )
            if param.maximum is not None and float(value) > float(param.maximum):
                raise InvalidWorkloadParameters(
                    f"parameter {param.name!r}={value} is above the maximum {param.maximum}"
                )
        if param.choices and str(value) not in param.choices:
            raise InvalidWorkloadParameters(
                f"parameter {param.name!r}={value!r} is not one of {list(param.choices)}"
            )
        resolved[param.name] = value
    return resolved


# ---------------------------------------------------------------------------
# command builders (one per registered workload, all fixed)
# ---------------------------------------------------------------------------

CLI = "enzyme-x"
PYTHON = "python3"


def _flag(args: list[str], name: str, value: Any) -> None:
    if value is None or value is False:
        return
    if value is True:
        args.append(f"--{name}")
        return
    args.extend([f"--{name}", str(value)])


def _build_embeddings(params: Mapping[str, Any]) -> list[str]:
    args = [
        PYTHON,
        "-m",
        "enzyme_x.hpc.worker",
        "--input",
        str(params["input"]),
        "--model",
        str(params["model"]),
        "--out",
        "embeddings",
        "--workers",
        str(params.get("workers", 1)),
        "--max-residues-per-batch",
        str(params.get("max_residues_per_batch", 8192)),
        "--max-batch-size",
        str(params.get("batch_size", 8)),
    ]
    return args


def _build_sequence_search(params: Mapping[str, Any]) -> list[str]:
    payload = {
        "identifier": str(params["identifier"]),
        "limit": int(params.get("limit", 25)),
        "sensitivity": str(params.get("sensitivity", "configured")),
    }
    return [
        CLI,
        "mcp",
        "call",
        "protein_ops.sequence_search",
        "--args",
        _json(payload),
    ]


def _build_sequence_cluster(params: Mapping[str, Any]) -> list[str]:
    payload = {
        "protein_ids": list(params["protein_ids"]),
        "min_identity": float(params.get("min_identity", 0.3)),
        "coverage": float(params.get("coverage", 0.8)),
        "sensitivity": str(params.get("sensitivity", "configured")),
    }
    return [CLI, "mcp", "call", "protein_ops.cluster", "--args", _json(payload)]


def _build_structure_prediction(params: Mapping[str, Any]) -> list[str]:
    args = [CLI, "structures", "predict", str(params["identifier"])]
    _flag(args, "engine", params.get("engine"))
    _flag(args, "seeds", params.get("seeds"))
    _flag(args, "device", params.get("device"))
    return args


def _build_interaction_prediction(params: Mapping[str, Any]) -> list[str]:
    args = [CLI, "interactions", "predict", str(params["identifier"])]
    _flag(args, "engine", params.get("engine"))
    if params.get("smiles"):
        _flag(args, "smiles", params["smiles"])
    if params.get("partner_protein"):
        _flag(args, "partner-protein", params["partner_protein"])
    _flag(args, "use-msa-server", params.get("use_msa_server"))
    return args


def _build_structural_features(params: Mapping[str, Any]) -> list[str]:
    args = [
        CLI,
        "structures",
        "features",
        str(params["identifier"]),
        "--source",
        str(params["source"]),
        "--external-id",
        str(params["external_id"]),
    ]
    _flag(args, "model-version", params.get("model_version"))
    _flag(args, "dssp", params.get("dssp"))
    _flag(args, "freesasa", params.get("freesasa"))
    return args


def _build_prediction_train(params: Mapping[str, Any]) -> list[str]:
    args = [CLI, "prediction", "train", "--target", str(params["target"])]
    _flag(args, "dataset-id", params.get("dataset_id"))
    _flag(args, "models", params.get("models"))
    _flag(args, "configs", params.get("configs"))
    _flag(args, "strategy", params.get("strategy"))
    _flag(args, "transform", params.get("transform"))
    _flag(args, "seed", params.get("seed"))
    return args


def _build_prediction_optimize(params: Mapping[str, Any]) -> list[str]:
    args = [
        CLI,
        "prediction",
        "optimize",
        "--target",
        str(params["target"]),
        "--model",
        str(params["model"]),
        "--trials",
        str(params.get("trials", 12)),
    ]
    _flag(args, "seed", params.get("seed"))
    _flag(args, "strategy", params.get("strategy"))
    _flag(args, "locked-fraction", params.get("locked_fraction"))
    return args


def _build_prediction_ablation(params: Mapping[str, Any]) -> list[str]:
    return [CLI, "prediction", "ablation", "--target", str(params["target"])]


def _build_active_learning_benchmark(params: Mapping[str, Any]) -> list[str]:
    args = [
        CLI,
        "active-learning",
        "benchmark",
        "--target",
        str(params["target"]),
        "--rounds",
        str(params.get("rounds", 4)),
        "--batch-size",
        str(params.get("batch_size", 3)),
    ]
    _flag(args, "seeds", params.get("seeds"))
    _flag(args, "strategies", params.get("strategies"))
    return args


def _json(payload: Mapping[str, Any]) -> str:
    import json

    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

_COMMON_LIMITATIONS = (
    "one registered task is one process on at most one GPU; independent items are fanned out "
    "across GPUs only as separate per-GPU tasks",
    "splitting one model across GPUs (tensor/pipeline parallelism), DDP/FSDP training and "
    "multi-node execution are not implemented",
    "resource and runtime values produced before a run are estimates, not measurements",
)

DEFINITIONS: tuple[WorkloadDefinition, ...] = (
    WorkloadDefinition(
        key="embedding_generation",
        kind=WorkloadKind.EMBEDDINGS,
        task_type="embedding",
        title="Protein embedding shards",
        description=(
            "Generate pooled embeddings for a JSONL of id/sequence records through the "
            "existing shard worker, which writes a checksummed manifest per shard and reuses "
            "valid outputs."
        ),
        builder=_build_embeddings,
        params=(
            WorkloadParam("input", ParamKind.STRING, "JSONL file with id/sequence records"),
            WorkloadParam(
                "model",
                ParamKind.ENUM,
                "Embedding model registry key",
                choices=("esm2-650m", "esm2-150m", "esm2-35m", "prott5", "saprot", "esmc-300m"),
                default="esm2-650m",
            ),
            WorkloadParam(
                "workers",
                ParamKind.INTEGER,
                "Worker processes (one per GPU when present)",
                default=1,
                minimum=1,
                maximum=8,
            ),
            WorkloadParam(
                "batch_size",
                ParamKind.INTEGER,
                "Max sequences per batch",
                default=8,
                minimum=1,
                maximum=32,
            ),
            WorkloadParam(
                "max_residues_per_batch",
                ParamKind.INTEGER,
                "Residue budget per batch",
                default=8192,
                minimum=256,
                maximum=65536,
            ),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=16384, gpus=1, walltime_minutes=240),
        estimate_profile=EstimateProfile(
            base_seconds=120.0,
            seconds_per_item=1.2,
            seconds_per_residue=0.002,
            base_ram_mb=4096,
            ram_mb_per_item=8,
            storage_bytes_per_item=2560 * 4,
            gpu_scaled=True,
            default_batch_size=8,
        ),
        software=SoftwareEnvironment(
            executables=(),
            python_packages=("torch", "transformers"),
            env_allowlist=("CUDA_VISIBLE_DEVICES", "HF_HOME", "TOKENIZERS_PARALLELISM"),
            notes="Model weights must already be cached on the node; nothing is downloaded here.",
        ),
        input_kinds=("jsonl id/sequence records",),
        output_expectations=(
            "embeddings/*.npy shards",
            "per-shard manifest with SHA-256 checksums",
            "stdout/stderr logs",
        ),
        supports_checkpoint=True,
        evidence_class="computational",
        limitations=(
            "GPU use depends on the worker's own device selection; requesting a GPU does not "
            "create one",
            "resume re-uses only shards whose manifest re-validates; partial shards are "
            "recomputed from scratch",
        ),
    ),
    WorkloadDefinition(
        key="sequence_search_mmseqs",
        kind=WorkloadKind.SEQUENCE_SEARCH,
        task_type="feature_generation",
        title="MMseqs2 sequence search",
        description=(
            "Search one stored sequence against the stored proteome through the existing "
            "protein-operations MMseqs2 path, with its configured identity/coverage thresholds "
            "and reported sensitivity."
        ),
        builder=_build_sequence_search,
        params=(
            WorkloadParam("identifier", ParamKind.STRING, "UniProt accession or protein id"),
            WorkloadParam(
                "limit", ParamKind.INTEGER, "Max hits", default=25, minimum=1, maximum=100
            ),
            WorkloadParam(
                "sensitivity",
                ParamKind.ENUM,
                "Threshold preset applied to the comparison",
                default="configured",
                choices=("strict", "configured", "loose"),
            ),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=60),
        estimate_profile=EstimateProfile(
            base_seconds=45.0,
            seconds_per_item=2.0,
            base_ram_mb=2048,
            storage_bytes_per_item=200_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(
            executables=("mmseqs",),
            python_packages=(),
            notes="Falls back to the greedy in-process clustering when mmseqs is absent.",
        ),
        input_kinds=("stored protein records (database)",),
        output_expectations=("hit table as JSON", "stdout/stderr logs"),
        evidence_class="sequence_derived",
        limitations=(
            "sensitivity is a threshold preset, not a guarantee: 'loose' widens the definition "
            "of a homologue and must be reported with any claim",
        ),
    ),
    WorkloadDefinition(
        key="sequence_clustering",
        kind=WorkloadKind.SEQUENCE_SEARCH,
        task_type="feature_generation",
        title="MMseqs2 clustering of stored sequences",
        description=(
            "Cluster 2–50 stored sequences through the existing protein-operations MMseqs2 "
            "clustering path and report cluster membership with the thresholds used."
        ),
        builder=_build_sequence_cluster,
        params=(
            WorkloadParam(
                "protein_ids",
                ParamKind.STRING,
                "Comma-separated protein ids (2–50)",
            ),
            WorkloadParam(
                "min_identity",
                ParamKind.FLOAT,
                "Minimum identity",
                default=0.3,
                minimum=0.0,
                maximum=1.0,
            ),
            WorkloadParam(
                "coverage",
                ParamKind.FLOAT,
                "Minimum alignment coverage",
                default=0.8,
                minimum=0.0,
                maximum=1.0,
            ),
            WorkloadParam(
                "sensitivity",
                ParamKind.ENUM,
                "Threshold preset",
                default="configured",
                choices=("strict", "configured", "loose"),
            ),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=60),
        estimate_profile=EstimateProfile(
            base_seconds=30.0,
            seconds_per_item=3.0,
            base_ram_mb=2048,
            storage_bytes_per_item=50_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(
            executables=("mmseqs",), notes="Greedy fallback when mmseqs is absent."
        ),
        input_kinds=("stored protein records (database)",),
        output_expectations=("cluster assignment table", "stdout/stderr logs"),
        evidence_class="sequence_derived",
    ),
    WorkloadDefinition(
        key="structure_prediction",
        kind=WorkloadKind.STRUCTURE_PREDICTION,
        task_type="structure_prediction",
        title="Structure prediction",
        description=(
            "Predict one structure with a registered engine (OpenFold3, ESMFold2, Boltz-2 or "
            "Chai-1). The result is a prediction and is registered as predicted, never as "
            "experimental."
        ),
        builder=_build_structure_prediction,
        params=(
            WorkloadParam("identifier", ParamKind.STRING, "UniProt accession or protein id"),
            WorkloadParam(
                "engine",
                ParamKind.ENUM,
                "Prediction engine",
                choices=("openfold3", "esmfold2", "boltz2", "chai1"),
                default="openfold3",
            ),
            WorkloadParam("seeds", ParamKind.STRING, "Comma-separated model seeds (e.g. 1,2)"),
            WorkloadParam("device", ParamKind.ENUM, "Device hint", choices=("cpu", "cuda")),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=32768, gpus=1, walltime_minutes=480),
        estimate_profile=EstimateProfile(
            base_seconds=300.0,
            seconds_per_item=0.0,
            seconds_per_residue=0.9,
            base_ram_mb=16384,
            ram_mb_per_residue=0.25,
            storage_bytes_per_item=2_000_000,
            storage_base_bytes=2_000_000,
            gpu_scaled=True,
        ),
        software=SoftwareEnvironment(
            python_packages=("torch",),
            optional_executables=("run_openfold", "boltz", "chai1"),
            env_allowlist=("CUDA_VISIBLE_DEVICES",),
            notes=(
                "one registered engine binary must be installed (OpenFold3, ESMFold2, Boltz-2 "
                "or Chai-1); weights and licences are the operator's responsibility"
            ),
        ),
        input_kinds=("stored protein sequence",),
        output_expectations=("coordinate file", "prediction metadata", "stdout/stderr logs"),
        gpu_required=True,
        evidence_class="structure_predicted",
        limitations=(
            "a predicted structure is a hypothesis about coordinates; it is not a measurement "
            "and cannot be cited as an experimental structure",
            "no GPU means this workload cannot run at all: the scheduler refuses rather than "
            "silently using a CPU fallback that does not exist for these engines",
        ),
    ),
    WorkloadDefinition(
        key="interaction_prediction",
        kind=WorkloadKind.INTERACTION_MODELLING,
        task_type="structure_prediction",
        title="Interaction hypothesis (protein–ligand or protein–protein)",
        description=(
            "Predict one interaction hypothesis through the existing interactions CLI. Output "
            "is a computational hypothesis, not measured binding."
        ),
        builder=_build_interaction_prediction,
        params=(
            WorkloadParam("identifier", ParamKind.STRING, "Target protein accession or id"),
            WorkloadParam("smiles", ParamKind.STRING, "Ligand SMILES (protein–ligand run)"),
            WorkloadParam(
                "partner_protein",
                ParamKind.STRING,
                "Partner protein id/accession (protein–protein)",
            ),
            WorkloadParam(
                "engine",
                ParamKind.ENUM,
                "Interaction engine",
                choices=("boltz2", "chai1"),
                default="boltz2",
            ),
            WorkloadParam(
                "use_msa_server",
                ParamKind.BOOLEAN,
                "Build MSAs via the engine's server (network at runtime)",
                default=False,
            ),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=32768, gpus=1, walltime_minutes=480),
        estimate_profile=EstimateProfile(
            base_seconds=600.0,
            seconds_per_item=0.0,
            seconds_per_residue=0.6,
            base_ram_mb=24576,
            ram_mb_per_residue=0.2,
            storage_bytes_per_item=3_000_000,
            storage_base_bytes=3_000_000,
            gpu_scaled=True,
        ),
        software=SoftwareEnvironment(
            executables=("boltz",),
            python_packages=("torch",),
            env_allowlist=("CUDA_VISIBLE_DEVICES",),
            notes="MSA-server mode needs network access on the node; keep it off by default.",
        ),
        input_kinds=("stored protein sequence", "ligand SMILES or partner protein"),
        output_expectations=("interaction hypothesis JSON", "confidence fields", "logs"),
        gpu_required=True,
        evidence_class="model_prediction",
        limitations=(
            "a predicted interaction is a hypothesis; it is never evidence of measured binding",
            "affinity-like scores from these engines are not experimental affinities",
        ),
    ),
    WorkloadDefinition(
        key="structural_features",
        kind=WorkloadKind.FEATURE_EXTRACTION,
        task_type="structural_features",
        title="Structural feature extraction",
        description=(
            "Extract versioned structural descriptors for one stored structure, optionally with "
            "DSSP secondary structure and FreeSASA accessibility (external binaries)."
        ),
        builder=_build_structural_features,
        params=(
            WorkloadParam("identifier", ParamKind.STRING, "Protein id or accession"),
            WorkloadParam("source", ParamKind.STRING, "Structure source"),
            WorkloadParam("external_id", ParamKind.STRING, "Structure id at that source"),
            WorkloadParam("model_version", ParamKind.STRING, "Source model version"),
            WorkloadParam("dssp", ParamKind.BOOLEAN, "Also run DSSP when installed", default=False),
            WorkloadParam(
                "freesasa", ParamKind.BOOLEAN, "Also run FreeSASA when installed", default=False
            ),
        ),
        default_resources=ResourceRequest(cpus=2, mem_mb=8192, gpus=0, walltime_minutes=60),
        estimate_profile=EstimateProfile(
            base_seconds=90.0,
            seconds_per_item=5.0,
            seconds_per_residue=0.05,
            base_ram_mb=2048,
            storage_bytes_per_item=50_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(
            optional_executables=("mkdssp", "freesasa"),
            notes=(
                "DSSP and FreeSASA are optional; when absent the feature set is smaller and "
                "says so."
            ),
        ),
        input_kinds=("stored structure coordinates",),
        output_expectations=("feature JSON per structure", "logs"),
        evidence_class="structure_derived",
    ),
    WorkloadDefinition(
        key="regression_training",
        kind=WorkloadKind.REGRESSION,
        task_type="training",
        title="Regression training with grouped CV",
        description=(
            "Train/evaluate registered regressors on one prediction dataset version with "
            "leakage-safe grouped cross-validation. Every run is retained."
        ),
        builder=_build_prediction_train,
        params=(
            WorkloadParam("target", ParamKind.STRING, "Prediction target key"),
            WorkloadParam("dataset_id", ParamKind.STRING, "Dataset version id"),
            WorkloadParam("models", ParamKind.STRING, "Comma-separated model keys"),
            WorkloadParam("configs", ParamKind.STRING, "Comma-separated feature config ids"),
            WorkloadParam(
                "strategy",
                ParamKind.ENUM,
                "Split strategy",
                default="sequence_cluster",
                choices=(
                    "sequence_cluster",
                    "protein",
                    "publication",
                    "chronological",
                    "random",
                ),
            ),
            WorkloadParam(
                "transform", ParamKind.ENUM, "Target transform", choices=("identity", "log1p")
            ),
            WorkloadParam("seed", ParamKind.INTEGER, "Random seed", minimum=0, maximum=2**31 - 1),
        ),
        default_resources=ResourceRequest(cpus=8, mem_mb=16384, gpus=0, walltime_minutes=240),
        estimate_profile=EstimateProfile(
            base_seconds=120.0,
            seconds_per_item=0.5,
            base_ram_mb=4096,
            ram_mb_per_item=4,
            storage_bytes_per_item=100_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(
            python_packages=("scikit-learn", "pandas", "numpy"),
            notes="CPU-only by design; small datasets rarely benefit from a GPU.",
        ),
        input_kinds=("versioned prediction dataset",),
        output_expectations=("training run records", "model artifacts", "logs"),
        evidence_class="computational",
        limitations=(
            "a random split is diagnostic only and must not be reported as generalization",
            "cross-validated metrics describe the dataset version trained on",
        ),
    ),
    WorkloadDefinition(
        key="hyperparameter_optimisation",
        kind=WorkloadKind.HYPERPARAMETER_OPTIMISATION,
        task_type="hyperparameter_trial",
        title="Hyperparameter search on training folds",
        description=(
            "Optuna search on training rows only, through the existing prediction CLI. The "
            "locked test is excluded by that command's own contract."
        ),
        builder=_build_prediction_optimize,
        params=(
            WorkloadParam("target", ParamKind.STRING, "Prediction target key"),
            WorkloadParam("model", ParamKind.STRING, "Model key to optimise"),
            WorkloadParam(
                "trials", ParamKind.INTEGER, "Number of trials", default=12, minimum=1, maximum=100
            ),
            WorkloadParam("seed", ParamKind.INTEGER, "Random seed", minimum=0, maximum=2**31 - 1),
            WorkloadParam(
                "strategy",
                ParamKind.ENUM,
                "Split strategy",
                default="sequence_cluster",
                choices=("sequence_cluster", "protein", "publication", "chronological"),
            ),
            WorkloadParam(
                "locked_fraction",
                ParamKind.FLOAT,
                "Locked-test fraction held out (never optimised against)",
                default=0.2,
                minimum=0.0,
                maximum=0.5,
            ),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=180),
        estimate_profile=EstimateProfile(
            base_seconds=60.0,
            seconds_per_item=20.0,
            base_ram_mb=2048,
            ram_mb_per_item=8,
            storage_bytes_per_item=200_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(python_packages=("optuna", "scikit-learn")),
        input_kinds=("versioned prediction dataset",),
        output_expectations=("trial table", "best-parameter record", "logs"),
        evidence_class="computational",
        limitations=(
            "a search over many trials selects on noise unless the comparison is replicated "
            "across seeds and validated on a held-out design",
        ),
    ),
    WorkloadDefinition(
        key="feature_ablation",
        kind=WorkloadKind.BATCH_ANALYSIS,
        task_type="evaluation",
        title="Feature-block ablation summary",
        description=(
            "Summarise per-feature-block performance through the existing prediction ablation "
            "command."
        ),
        builder=_build_prediction_ablation,
        params=(WorkloadParam("target", ParamKind.STRING, "Prediction target key"),),
        default_resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=120),
        estimate_profile=EstimateProfile(
            base_seconds=60.0,
            seconds_per_item=1.0,
            base_ram_mb=2048,
            storage_bytes_per_item=100_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(python_packages=("scikit-learn",)),
        input_kinds=("versioned prediction dataset",),
        output_expectations=("ablation table", "logs"),
        evidence_class="computational",
    ),
    WorkloadDefinition(
        key="active_learning_benchmark",
        kind=WorkloadKind.BATCH_ANALYSIS,
        task_type="benchmark",
        title="Retrospective active-learning benchmark",
        description=(
            "Multi-seed retrospective acquisition benchmark through the existing CLI, with "
            "hidden-label isolation inside the simulator."
        ),
        builder=_build_active_learning_benchmark,
        params=(
            WorkloadParam("target", ParamKind.STRING, "Prediction target key"),
            WorkloadParam("seeds", ParamKind.STRING, "Comma-separated seeds"),
            WorkloadParam(
                "rounds", ParamKind.INTEGER, "Acquisition rounds", default=4, minimum=1, maximum=12
            ),
            WorkloadParam(
                "batch_size",
                ParamKind.INTEGER,
                "Batch size per round",
                default=3,
                minimum=1,
                maximum=25,
            ),
            WorkloadParam("strategies", ParamKind.STRING, "Comma-separated strategy names"),
        ),
        default_resources=ResourceRequest(cpus=4, mem_mb=8192, gpus=0, walltime_minutes=180),
        estimate_profile=EstimateProfile(
            base_seconds=120.0,
            seconds_per_item=15.0,
            base_ram_mb=2048,
            ram_mb_per_item=4,
            storage_bytes_per_item=200_000,
            gpu_scaled=False,
        ),
        software=SoftwareEnvironment(python_packages=("scikit-learn",)),
        input_kinds=("stored observations and candidate pool",),
        output_expectations=("persisted evaluation rows", "benchmark id", "logs"),
        evidence_class="simulation",
        limitations=(
            "this is a retrospective simulation over known labels, not prospective evidence",
        ),
    ),
)

DEFINITIONS_BY_KEY: dict[str, WorkloadDefinition] = {item.key: item for item in DEFINITIONS}


def get_definition(key: str) -> WorkloadDefinition:
    definition = DEFINITIONS_BY_KEY.get(key)
    if definition is None:
        raise UnknownWorkloadError(
            f"unknown workload {key!r}; registered: {sorted(DEFINITIONS_BY_KEY)}"
        )
    return definition


def definitions_for_kind(kind: WorkloadKind | str) -> list[WorkloadDefinition]:
    wanted = kind.value if isinstance(kind, WorkloadKind) else str(kind)
    return [item for item in DEFINITIONS if item.kind.value == wanted]


def build_command(definition: WorkloadDefinition, params: Mapping[str, Any]) -> list[str]:
    """The one place a command is produced: validated parameters, fixed template."""
    resolved = validate_params(definition, params)
    command = definition.builder(resolved)
    if not command or any(not isinstance(part, str) or not part for part in command):
        raise InvalidWorkloadParameters(f"workload {definition.key!r} produced an invalid command")
    return command


def resolve_workload(
    key: str, params: Mapping[str, Any]
) -> tuple[WorkloadDefinition, dict[str, Any], list[str]]:
    definition = get_definition(key)
    resolved = validate_params(definition, params)
    return definition, resolved, build_command(definition, resolved)


def catalogue() -> dict[str, Any]:
    """Every registered workload, its parameters, software needs and limitations."""
    return {
        "version": WORKLOAD_DEFINITION_VERSION,
        "count": len(DEFINITIONS),
        "kinds": [kind.value for kind in WorkloadKind],
        "workloads": [item.describe() for item in DEFINITIONS],
        "rules": [
            "an agent supplies parameter values only; the command is built from a fixed template",
            "string parameters cannot start with '-' and cannot contain control characters",
            "one task uses one GPU at most; per-item fan-out is planned as separate tasks, "
            "and model-splitting / distributed training is not implemented",
        ],
    }


def declared_checks(definition: WorkloadDefinition, available: Mapping[str, Any]) -> dict[str, Any]:
    """Which declared executables/packages are present, without pretending to know versions."""
    executables = {name: bool(available.get(name)) for name in definition.software.executables}
    packages: dict[str, bool] = {}
    from importlib import util as importlib_util

    for package in definition.software.python_packages:
        packages[package] = importlib_util.find_spec(package.replace("-", "_")) is not None
    optional: dict[str, bool] = {
        name: bool(available.get(name)) for name in definition.software.optional_executables
    }
    for package in definition.software.optional_python_packages:
        optional[package] = importlib_util.find_spec(package.replace("-", "_")) is not None
    return {
        "executables": executables,
        "python_packages": packages,
        "optional": optional,
        "ready": all(executables.values()) and all(packages.values()),
        "missing": sorted([name for name, ok in executables.items() if not ok])
        + sorted([name for name, ok in packages.items() if not ok]),
        "optional_missing": sorted(name for name, ok in optional.items() if not ok),
    }


def merge_input_checksums(items: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Validate declared input artifacts: a name and a checksum for each."""
    merged: dict[str, str] = {}
    for item in items:
        name = str(item.get("name") or "").strip()
        checksum = str(item.get("sha256") or "").strip().lower()
        if not name or not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", name):
            raise InvalidWorkloadParameters(
                f"input artifact name must match [A-Za-z0-9._-]: {name!r}"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise InvalidWorkloadParameters(
                f"input artifact {name!r} needs a 64-hex sha256 checksum"
            )
        merged[name] = checksum
    return merged
