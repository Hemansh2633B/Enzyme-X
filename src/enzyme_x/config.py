"""Application configuration for Enzyme-X.

Configuration is environment-driven (``.env`` or real environment variables).
All values are optional and fall back to sensible defaults. No credentials are
required for public source access (PAZy, UniProt, Europe PMC).

The settings object can also be constructed directly with keyword arguments,
which makes it trivial to override paths in tests without touching the
environment.
"""

from __future__ import annotations

import ipaddress
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_dir() -> Path:
    """Resolve a writable data directory.

    Order of preference:
    1. ``ENZYME_X_DATA_DIR`` if set.
    2. A ``./data`` directory inside the project root (when run from a checkout).
    3. ``~/.enzyme-x`` as a last resort.
    """
    env = os.environ.get("ENZYME_X_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parents[2]
    candidate = here / "data"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except (OSError, PermissionError):
        fallback = Path.home() / ".enzyme-x"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class Settings(BaseSettings):
    """Enzyme-X runtime settings.

    All settings are prefixed with ``ENZYME_X_`` in the environment.
    """

    model_config = SettingsConfigDict(
        env_prefix="ENZYME_X_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: str = Field(default="development", description="development | test | production")
    log_level: str = Field(default="INFO", description="Logging level")

    data_dir: Path = Field(default_factory=_default_data_dir)

    database_url: str | None = Field(
        default=None,
        description="SQLAlchemy URL. Defaults to a SQLite file inside data_dir.",
    )

    # Network reliability
    request_timeout: float = Field(default=30.0, description="HTTP request timeout (seconds)")
    retry_count: int = Field(default=4, description="Max retries with exponential backoff")
    rate_limit_backoff: float = Field(default=5.0, description="Backoff seconds on HTTP 429")
    max_records: int = Field(
        default=0, description="Max records to retrieve per sync (0 = unlimited)"
    )
    verify_ssl: bool = Field(default=True, description="Verify TLS certificates for HTTPX")

    # -- Protein intelligence (Phase 2) -------------------------------------
    # Default protein language model. Weights are downloaded lazily (only
    # when embeddings are requested) into derived/models and are never
    # committed to Git. Set protein_local_files_only to disable downloads.
    protein_model_id: str = Field(
        default="facebook/esm2_t33_650M_UR50D",
        description="Default protein model id (ESM-2 650M flagship).",
    )
    protein_model_revision: str | None = Field(
        default=None, description="Pinned model revision (commit hash); None = resolve latest"
    )
    protein_require_pinned_revision: bool = Field(
        default=False,
        description=(
            "Refuse to embed with an unpinned revision ('latest'). Turn on for any run that "
            "writes an artifact or export; see configs/model_pins.json."
        ),
    )
    protein_device: str = Field(default="auto", description="auto | cpu | cuda | cuda:N")
    protein_dtype: str = Field(default="auto", description="auto | float32 | float16 | bfloat16")
    protein_batch_size: int = Field(default=4, description="Inference batch size")
    protein_max_residues_per_window: int = Field(
        default=1000, description="Max residues per embedding window"
    )
    protein_window_overlap: int = Field(
        default=128, description="Overlap (residues) between windows for long sequences"
    )
    protein_pooling: str = Field(default="mean", description="mean | max")
    protein_layer: int | None = Field(
        default=None, description="Transformer layer index; None = last hidden layer"
    )
    protein_save_residue_embeddings: bool = Field(
        default=False, description="Persist residue-level embeddings"
    )
    protein_local_files_only: bool = Field(
        default=False, description="Never download model weights (local cache only)"
    )
    # Alternative PLM backends + structure-aware tokens (advanced models).
    saprot_tokens_file: Path | None = Field(
        default=None,
        description="TSV file: UniProt accession <TAB> SaProt 3Di structure tokens",
    )
    saprot_trust_remote_code: bool = Field(
        default=False,
        description="Allow trust_remote_code when loading SaProt weights (off by default)",
    )
    # External structure/interaction tools (subprocess runners; optional).
    openfold3_path: str | None = Field(
        default=None, description="Path to run_openfold executable (default: from PATH)"
    )
    boltz_path: str | None = Field(
        default=None, description="Path to boltz executable (default: from PATH)"
    )
    boltz_use_msa_server: bool = Field(
        default=False,
        description="Let Boltz build MSAs via its server (network) instead of single-sequence mode",
    )
    structure_tool_timeout_seconds: float = Field(
        default=3600.0, description="Timeout for OpenFold3/Boltz subprocess runs"
    )
    # External simulation executables. Python engines are core dependencies;
    # these paths are only used by subprocess adapters and doctor checks.
    vina_path: str | None = Field(default=None, description="AutoDock Vina executable")
    gromacs_path: str | None = Field(default=None, description="GROMACS gmx/gmx_mpi executable")
    simulation_timeout_seconds: float = Field(
        default=3600.0, description="Default timeout for simulation subprocesses"
    )
    # Candidate execution is opt-in.  Recommendations may still persist a
    # deferred outcome, or callers may explicitly queue a run with execute=False.
    simulation_auto_execute: bool = Field(
        default=False, description="Execute candidate simulation runs automatically"
    )
    simulation_engine: str = Field(
        default="bioemu", description="Default engine for candidate computation"
    )
    simulation_num_samples: int = Field(
        default=1, ge=1, le=100_000, description="BioEmu samples per candidate test"
    )
    # Planning estimates are heuristics, not measured engine/GPU benchmarks.
    simulation_estimate_fixed_seconds: float = Field(
        default=30.0, ge=0, description="Fixed per-candidate planning estimate in seconds"
    )
    simulation_estimate_seconds_per_sample: float = Field(
        default=60.0, ge=0, description="BioEmu planning seconds per requested sample"
    )
    simulation_estimate_seconds_per_step: float = Field(
        default=0.01, ge=0, description="OpenMM planning seconds per step"
    )
    # Zero disables a cap.  Caps apply before submission/execution and produce
    # explicit deferred outcomes for candidates that do not fit.
    simulation_max_candidates: int = Field(
        default=100,
        ge=0,
        description="Maximum candidate simulations per recommendation (0=unlimited)",
    )
    simulation_max_estimated_seconds: float = Field(
        default=3600.0, ge=0, description="Maximum estimated compute seconds (0=unlimited)"
    )
    simulation_max_cost_units: float = Field(
        default=1000.0, ge=0, description="Maximum abstract compute units (0=unlimited)"
    )

    # Sprint 2/3 foundation/structure/interaction providers (all optional).
    esmc_model_id: str | None = Field(
        default=None,
        description="Biohub ESMC repo id (e.g. biohub/ESMC-300M); None uses registry default",
    )
    esmc_revision: str | None = Field(
        default=None, description="Pinned ESMC checkpoint revision; None = latest"
    )
    esm3_model_id: str | None = Field(
        default=None,
        description="ESM3 model identifier (e.g. esm3-open); None uses registry default",
    )
    esmfold2_model_id: str | None = Field(
        default=None,
        description="Biohub ESMFold2 repo id (biohub/ESMFold2-Fast default in registry)",
    )
    alphafold3_path: str | None = Field(
        default=None, description="Path to AlphaFold3 runner (official repo; never bundled)"
    )
    alphafold3_model_dir: str | None = Field(
        default=None,
        description="Path to operator-supplied AF3 model parameters (request-gated; never bundled)",
    )
    alphafold3_db_dir: str | None = Field(
        default=None, description="Path to AF3 genetic databases (operator-provisioned)"
    )
    chai_lab_path: str | None = Field(
        default=None, description="Path to chai-lab executable (default: from PATH)"
    )
    foldseek_path: str | None = Field(
        default=None, description="Path to foldseek executable (default: from PATH)"
    )
    dssp_path: str | None = Field(
        default=None, description="Path to mkdssp executable (default: dssp/mkdssp from PATH)"
    )
    freesasa_path: str | None = Field(
        default=None, description="Path to freesasa executable (default: from PATH)"
    )
    hmmsearch_path: str | None = Field(
        default=None, description="Path to hmmsearch executable (default: from PATH)"
    )
    interproscan_path: str | None = Field(
        default=None, description="Path to interproscan.sh executable (default: from PATH)"
    )
    bionemo_endpoint: str | None = Field(
        default=None,
        description="BioNeMo NIM base URL (env-only; no URL is bundled in code)",
    )
    bionemo_api_key_env: str | None = Field(
        default=None,
        description="Name of the environment variable holding the BioNeMo API key (never the key)",
    )
    bionemo_timeout_seconds: float = Field(default=120.0, description="BioNeMo request timeout")

    # Model gateway / BioNeMo NIM profiles (Milestone 5). Only endpoint URLs and
    # the *name* of the env var holding the key are configured; keys themselves
    # are read at call time and never stored, logged or written to provenance.
    nim_profile: str = Field(
        default="self-hosted",
        description="Default NIM deployment profile: 'self-hosted' or 'hosted'",
    )
    nim_self_hosted_endpoint: str | None = Field(
        default=None,
        description=(
            "Base URL of a self-hosted NIM (for example http://localhost:8000); "
            "no default is bundled"
        ),
    )
    nim_hosted_endpoint: str | None = Field(
        default=None,
        description="Base URL of the hosted NIM service (e.g. https://health.api.nvidia.com)",
    )
    nim_api_key_env: str = Field(
        default="NGC_API_KEY",
        description="Name of the env var (or secret-manager key) holding the NIM API key",
    )
    nim_request_timeout_seconds: float = Field(
        default=300.0, description="Per-request NIM timeout (structure prediction is slow)"
    )
    nim_readiness_timeout_seconds: float = Field(
        default=5.0, description="Timeout for NIM health/readiness probes"
    )
    nim_poll_interval_seconds: float = Field(
        default=5.0, description="Initial poll interval for asynchronous NIM jobs"
    )
    nim_poll_timeout_seconds: float = Field(
        default=1800.0, description="Total budget for an asynchronous NIM job"
    )
    nim_max_retries: int = Field(default=2, description="Retries for 429/5xx NIM responses")
    nim_retry_backoff_seconds: float = Field(
        default=2.0, description="Base exponential backoff between NIM retries"
    )
    nim_allow_unverified_endpoints: bool = Field(
        default=False,
        description="Allow NIM specs whose current docs could not be verified (off by default)",
    )
    nim_licence_policy: str = Field(
        default="enforce",
        description="'enforce' blocks conflicting/unresolved licences, 'warn' only logs",
    )
    nim_artifact_dir: str | None = Field(
        default=None,
        description="Directory for checksummed NIM artefacts (default: <data_dir>/artifacts/nim)",
    )
    nim_routing_policy: str = Field(
        default="local-first",
        description="Default routing policy: 'local-first', 'hosted-first' or 'benchmark'",
    )
    nim_hosted_budget_usd: float | None = Field(
        default=None, description="Optional per-session budget ceiling for hosted NIM calls"
    )
    pet_design_scope_enabled: bool = Field(
        default=False,
        description="Enable PETase-scoped generative design (ProteinMPNN/RFdiffusion)",
    )
    pet_design_scope: str = Field(
        default="pet_degradation",
        description="Name the generative design scope must declare when enabled",
    )

    # Protein tool catalogue (Milestone 6). Thresholds are fixed, named and
    # reported with every comparison; they are never tuned per query.
    pfam_hmm_path: str | None = Field(
        default=None,
        description="Path to a Pfam-A.hmm (or other profile HMM) database for hmmscan",
    )
    protein_operations_dir: Path | None = Field(
        default=None,
        description=(
            "Directory for tool-catalogue artefacts "
            "(default: <data_dir>/artifacts/protein_operations)"
        ),
    )
    protein_identity_homology_min: float = Field(
        default=0.30, description="Pairwise identity at/above which a homologue is inferred"
    )
    protein_identity_similar_min: float = Field(
        default=0.15, description="Pairwise identity at/above which sequences are called similar"
    )
    protein_coverage_min: float = Field(
        default=0.70, description="Alignment coverage required for a homology inference to stand"
    )
    protein_homology_evalue_max: float = Field(
        default=1e-3, description="E-value ceiling for a search hit to be treated as a homologue"
    )
    protein_foldseek_prob_min: float = Field(
        default=0.50,
        description="Foldseek probability at/above which a structural match is reported",
    )
    dossier_max_homologues: int = Field(default=25, description="Homologue rows kept in a dossier")
    dossier_max_experiments: int = Field(
        default=50, description="Experiment rows kept in a dossier"
    )

    # Prediction / regression (Phase 3). All optional; CPU-only by design.
    prediction_random_seed: int = Field(default=42, description="Seed for splits and training")

    # Autonomous research (Phase 4). LLM use is off unless an OpenAI-compatible
    # endpoint + model are configured (llm_* above); deterministic mode is default.
    research_max_iterations: int = Field(default=3, description="Max EGIR rounds per session")
    research_max_searches_per_iteration: int = Field(
        default=10, description="Bounded literature searches per iteration"
    )
    research_max_publications_per_iteration: int = Field(
        default=25, description="Bounded publications processed per iteration"
    )
    research_max_llm_calls_per_session: int = Field(
        default=50, description="Hard LLM-call budget per research session"
    )
    research_max_retries: int = Field(default=2, description="Max retries per agent task")
    research_request_timeout: float = Field(
        default=120.0, description="Provider/search request timeout seconds"
    )
    research_auto_promote_champion: bool = Field(
        default=False,
        description="Allow auto-promotion when Phase 3 criteria pass (default: human review)",
    )
    research_promotion_margin: float = Field(
        default=0.02, description="Min relative OOF RMSE improvement to promote"
    )
    research_plateau_rounds: int = Field(
        default=2, description="Consecutive no-progress rounds before termination"
    )

    # Execution harness (Milestone H1). Optional LangGraph / Deep Agents extras
    # are detected at runtime; the deterministic engine always works.
    harness_enabled: bool = Field(
        default=True, description="Enable the execution harness (deterministic engine)."
    )
    harness_default_engine: str = Field(
        default="deterministic",
        description="deterministic | langgraph | deep_agent (optional engines require extras)",
    )
    harness_max_steps: int = Field(default=20, description="Max plan steps per harness run")
    harness_max_tool_calls: int = Field(
        default=40, description="Max tool invocations per harness run"
    )
    harness_max_seconds: float = Field(
        default=600.0, description="Wall-clock budget per harness run (seconds)"
    )
    harness_max_retries_per_step: int = Field(
        default=1, description="Retries for a failed harness step"
    )
    harness_max_approvals_per_run: int = Field(
        default=25, description="Cap on approval requests recorded for one run"
    )
    harness_allow_network_tools: bool = Field(
        default=True,
        description=(
            "Allow harness tools that perform bounded outbound reads "
            "(literature search). Writes/promotions stay approval-gated."
        ),
    )
    harness_checkpoint_dir: Path | None = Field(
        default=None,
        description="Checkpoint root (default: derived_dir/harness/checkpoints)",
    )
    harness_max_checkpoints_per_run: int = Field(
        default=100, description="Checkpoint files retained per run"
    )
    harness_deep_agent_model: str | None = Field(
        default=None,
        description=(
            "Explicit provider:model for the Deep Agents engine. No default: "
            "the harness never calls an unconfigured model."
        ),
    )
    harness_deep_agent_thread_limit: int = Field(
        default=24, description="Max agent turns for a deep-agent run"
    )
    # Optional agent runtime (Milestone 1). Everything here is inert unless
    # agent_harness_enabled is true; the core install imports none of the SDKs.
    agent_harness_enabled: bool = Field(
        default=False,
        description="Enable the optional agent runtime (requires the 'agents' extra).",
    )
    agent_harness_engine: str = Field(
        default="deep_agents",
        description="deep_agents | fake | none (fake is offline, for tests/demos).",
    )
    agent_harness_providers: str | None = Field(
        default=None,
        description=(
            "JSON list of provider specs. Credentials are environment-variable "
            "NAMES (api_key_env), never values."
        ),
    )
    agent_harness_models: str | None = Field(
        default=None,
        description="JSON list of {provider, alias, model_id, capabilities} declarations.",
    )
    agent_harness_roles: str | None = Field(
        default=None,
        description=(
            'JSON mapping of role -> "provider:alias" (or object), e.g. '
            '{"supervisor": "main:reasoner", "worker": "main:cheap"}.'
        ),
    )
    agent_harness_routing: str | None = Field(
        default=None,
        description="JSON routing policy overrides (capability requirements, provider allowlist).",
    )
    agent_harness_telemetry: str = Field(default="events", description="events | events+otel | off")
    agent_harness_checkpoint_backend: str = Field(
        default="auto", description="auto | sqlite | memory"
    )
    agent_harness_checkpoint_dir: Path | None = Field(
        default=None, description="Checkpoint root (default: derived/harness/agent)"
    )
    agent_harness_max_workers: int = Field(default=2, description="Maximum concurrent agent tasks")
    agent_harness_task_timeout: float = Field(
        default=300.0, description="Wall-clock budget per agent task (seconds)"
    )
    agent_harness_session_timeout: float = Field(
        default=1800.0, description="Wall-clock budget per EGIR session (seconds)"
    )
    agent_harness_max_tool_calls: int = Field(
        default=20, description="Maximum tool calls per agent task"
    )
    agent_harness_max_delegation_depth: int = Field(
        default=2, description="Maximum supervisor->worker delegation depth"
    )
    agent_harness_max_model_calls: int = Field(
        default=30, description="Maximum model calls per agent task"
    )
    agent_harness_max_tokens: int = Field(
        default=200_000, description="Maximum total tokens per agent task"
    )
    agent_harness_max_cost_usd: float | None = Field(
        default=None, description="Optional cost ceiling per agent task (USD)"
    )
    agent_harness_max_retries: int = Field(
        default=1, description="Retries per agent task on adapter failure"
    )
    agent_harness_max_context_bytes: int = Field(
        default=200_000, description="Maximum prompt/context size per model call (bytes)"
    )
    agent_harness_max_artifact_bytes: int = Field(
        default=1_000_000, description="Maximum agent output size persisted (bytes)"
    )
    agent_harness_max_payload_bytes: int = Field(
        default=100_000, description="Maximum accepted task payload size (bytes)"
    )
    agent_harness_system_prompt_extra: str = Field(
        default="", description="Operator-supplied additional system instructions"
    )

    # -- MCP integration layer (Milestone 2) ---------------------------------
    # The layer is importable without the optional `mcp` extra; these settings
    # only matter once a server or client is actually built.
    mcp_network_enabled: bool = Field(
        default=False,
        description="Expose network-class MCP tools (SSRF-guarded). Off by default.",
    )
    mcp_enable_write_tools: bool = Field(
        default=False,
        description="Register write/compute MCP tools. Off by default; they still need grants.",
    )
    mcp_enable_compute_tools: bool = Field(
        default=False,
        description=(
            "Register COMPUTE-class protein tools (external binaries, embeddings, "
            "structure prediction) over MCP. Off by default; each call still needs an "
            "explicit grant, a role and the policy engine."
        ),
    )
    mcp_default_role: str = Field(
        default="worker", description="Agent role assumed by a local stdio session."
    )
    mcp_tool_timeout_seconds: float = Field(
        default=30.0, description="Upper bound on any single MCP call (seconds)."
    )
    mcp_max_output_bytes: int = Field(
        default=128_000, description="Cap on a normalised MCP tool result payload."
    )
    mcp_max_items: int = Field(
        default=100, description="Cap on list items returned by one MCP call."
    )
    mcp_rate_limit_per_minute: int = Field(
        default=120, description="Per-caller rate limit for MCP calls (0 disables)."
    )
    mcp_max_concurrency: int = Field(
        default=4, description="Maximum concurrent MCP calls for one tool (0 disables)."
    )
    mcp_circuit_failure_threshold: int = Field(
        default=5, description="Consecutive failures before a tool's breaker opens."
    )
    mcp_circuit_cooldown_seconds: float = Field(
        default=30.0, description="How long an open breaker stays open (seconds)."
    )
    mcp_audit_path: Path | None = Field(
        default=None,
        description="Append-only JSONL audit log (default: derived/mcp/audit.jsonl).",
    )
    mcp_http_host: str = Field(default="127.0.0.1", description="Streamable HTTP bind host.")
    mcp_http_port: int = Field(default=8000, description="Streamable HTTP bind port.")
    mcp_http_path: str = Field(default="/mcp", description="Streamable HTTP endpoint path.")
    mcp_http_issuer_url: str | None = Field(
        default=None, description="OAuth 2.1 authorization server URL (token issuer)."
    )
    mcp_http_resource_url: str | None = Field(
        default=None, description="Public URL of this MCP endpoint (token audience)."
    )
    mcp_http_scopes: str = Field(
        default="", description="Comma-separated scopes every bearer token must carry."
    )
    mcp_http_tokens: str | None = Field(
        default=None,
        description=(
            "JSON map of bearer token -> {subject, role, scopes, grants}. Secret values; "
            "never logged. Empty means the remote transport cannot start."
        ),
    )
    mcp_http_allowed_hosts: str = Field(
        default="",
        description="Comma-separated Host header allowlist (empty: loopback only).",
    )
    mcp_http_allowed_origins: str = Field(
        default="", description="Comma-separated Origin allowlist for the HTTP transport."
    )
    mcp_external_servers: str | None = Field(
        default=None,
        description=(
            "JSON allowlist of external MCP servers. Disabled by default; each enabled "
            "entry must grant explicit tool names."
        ),
    )

    # -- literature intelligence (Milestone 4) -------------------------------
    literature_providers: str = Field(
        default="europe_pmc,crossref,openalex,pubmed",
        description="Comma-separated canonical bibliographic providers.",
    )
    literature_optional_providers: str = Field(
        default="",
        description=(
            "Comma-separated optional providers (unpaywall, semantic_scholar). Empty by "
            "default: each one needs its own credentials and its API terms apply."
        ),
    )
    literature_contact_email: str | None = Field(
        default=None,
        description="Contact address sent to Crossref/OpenAlex/NCBI (polite-pool identifier).",
    )
    ncbi_api_key: str | None = Field(
        default=None, description="Optional NCBI E-utilities API key (never logged)."
    )
    unpaywall_email: str | None = Field(
        default=None, description="Contact email required by the Unpaywall API."
    )
    semantic_scholar_api_key: str | None = Field(
        default=None, description="Optional Semantic Scholar API key (never logged)."
    )
    literature_max_results: int = Field(
        default=25, description="Hard cap on works returned by one federated search."
    )
    literature_timeout_seconds: float = Field(
        default=20.0, description="Per-provider request budget for literature calls."
    )
    literature_max_graph_nodes: int = Field(
        default=50, description="Cap on citation-graph nodes built in one request."
    )
    literature_model_rerank: bool = Field(
        default=False,
        description=(
            "Enable advisory model reranking on top of the deterministic ranking. "
            "Off by default; the deterministic score is always reported."
        ),
    )
    literature_rerank_model: str | None = Field(
        default=None, description="Model identifier recorded when reranking is enabled."
    )
    literature_max_claims: int = Field(
        default=50, description="Cap on claim candidates staged from one document."
    )

    # WP2: reference enzymes for the relative-activity target. Configuration, not code: each entry
    # is {"label": ..., "accession": ..., "sequence": ..., "notes": ...} and a row only matches by
    # sequence identity (never by name). Ships empty — nothing is assumed about which enzyme a
    # publication used as its reference.
    relative_activity_references: list[dict] = Field(
        default_factory=list,
        description="Reference enzymes for relative_activity (label/accession/sequence).",
    )
    prediction_min_observations: int = Field(
        default=30, description="Min aggregated observations to consider training eligible"
    )
    prediction_min_proteins: int = Field(
        default=10, description="Min independent proteins for training eligibility"
    )
    prediction_min_publications: int = Field(
        default=3, description="Min publications for training eligibility"
    )
    prediction_sequence_identity_threshold: float = Field(
        default=0.9,
        description="Sequence-similarity threshold for leakage-safe clustering",
    )
    prediction_mmseqs2_path: str | None = Field(
        default=None, description="Optional path to an mmseqs2 binary (else greedy fallback)"
    )

    # Agent-controlled scientific ML (Milestone 7). Budgets are enforced per
    # request; approval_above_runs is the threshold that needs an explicit
    # approval record. Locked-test evaluation is off unless an operator enables
    # it deliberately.
    ml_max_runs_per_request: int = Field(
        default=12, description="Max training runs a single ML request may execute"
    )
    ml_max_models_per_request: int = Field(
        default=6, description="Max distinct model keys in a single ML request"
    )
    ml_max_feature_configs_per_request: int = Field(
        default=6, description="Max distinct feature configurations in a single ML request"
    )
    ml_max_seeds_per_request: int = Field(
        default=5, description="Max seeds a single ML request may sweep"
    )
    ml_max_folds: int = Field(default=5, description="Max cross-validation folds per request")
    ml_max_planner_experiments: int = Field(
        default=6, description="Max experiments the planner may propose at once"
    )
    ml_max_runtime_minutes: float = Field(
        default=240.0, description="Estimated runtime ceiling for one ML request"
    )
    ml_max_artifact_bytes: int = Field(
        default=50_000_000, description="Estimated artefact ceiling for one ML request"
    )
    ml_require_approval_above_runs: int = Field(
        default=4, description="Run count above which an approval record is required"
    )
    ml_min_seeds_for_selection: int = Field(
        default=3, description="Seeds required before a selection claim is allowed"
    )
    ml_locked_test_enabled: bool = Field(
        default=False,
        description=(
            "Operator switch for locked-test evaluation; off by default and never implied by "
            "an agent request"
        ),
    )
    ml_operations_dir: Path | None = Field(
        default=None,
        description=(
            "Directory for ML operation artefacts (default: <data_dir>/artifacts/ml_operations)"
        ),
    )

    # -- Agent HPC operations (Milestone 8) ----------------------------------
    # Agents may inspect, estimate and plan freely. Submitting is gated by a recorded
    # human approval (expensive or queue-submitting work) and by the budgets below,
    # which are checked against the job records already on disk. Budgets are enabled
    # by default: an unbounded autonomous submitter is not a safe default.
    hpc_agent_require_approval: bool = Field(
        default=True,
        description="Require a recorded human approval before an agent may submit a job",
    )
    hpc_agent_auto_approve_cpu_hours: float = Field(
        default=0.5,
        description="CPU-hours at or below which a small CPU-only run may skip approval",
    )
    hpc_agent_auto_approve_gpu_workloads: bool = Field(
        default=False, description="Allow GPU workloads to skip a human approval (not advised)"
    )
    hpc_agent_approve_above_walltime_minutes: int = Field(
        default=240, description="Wall-clock minutes above which an approval is always required"
    )
    hpc_agent_approve_above_storage_gb: int = Field(
        default=50, description="Expected artifact size (GiB) above which approval is required"
    )
    hpc_agent_approve_queue: bool = Field(
        default=True, description="Require approval for submissions to a real queue (Slurm)"
    )
    hpc_agent_refuse_multi_gpu: bool = Field(
        default=True,
        description="Refuse multi-GPU requests: the launcher runs one task per GPU slot",
    )
    hpc_agent_budget_enforced: bool = Field(
        default=True, description="Enforce the per-user/per-session compute budgets"
    )
    hpc_agent_max_jobs_per_window: int = Field(
        default=20, description="Max agent-submitted jobs inside the budget window"
    )
    hpc_agent_window_hours: float = Field(
        default=24.0, description="Rolling window in hours for the job-count budget"
    )
    hpc_agent_max_jobs_per_session: int = Field(
        default=10, description="Max agent-submitted jobs for one research session"
    )
    hpc_agent_max_concurrent: int = Field(
        default=4, description="Max queued/running jobs from this deployment"
    )
    hpc_agent_max_cpu_hours: float = Field(
        default=96.0, description="CPU-hour budget inside the window"
    )
    hpc_agent_max_gpu_hours: float = Field(
        default=16.0, description="GPU-hour budget inside the window"
    )
    hpc_agent_max_walltime_minutes: int = Field(
        default=720, description="Per-job wall-clock ceiling for agent submissions"
    )
    hpc_agent_max_storage_gb: int = Field(
        default=200, description="Recorded + planned artifact storage ceiling (GiB)"
    )
    hpc_slurm_partition: str | None = Field(
        default=None, description="Default Slurm partition for agent submissions"
    )
    hpc_slurm_account: str | None = Field(
        default=None, description="Default Slurm account/project for agent submissions"
    )
    hpc_env_allowlist: str | None = Field(
        default=None,
        description=(
            "Extra environment variable names a job may inherit, comma-separated. Never put "
            "secrets here: credentials stay in the operator's own configuration."
        ),
    )
    hpc_remote_executor: str | None = Field(
        default=None,
        description=(
            "Operator-supplied '<module>:<factory>' returning a remote executor. Empty means "
            "no remote compute; Enzyme-X ships no third-party compute credentials."
        ),
    )
    hpc_operations_dir: Path | None = Field(
        default=None,
        description=(
            "Directory for HPC operation artefacts and reproducibility manifests "
            "(default: <data_dir>/hpc/operations)"
        ),
    )

    # -- Specialist research workforce (Milestone 9) ----------------------
    workforce_project: str = Field(
        default="default", description="Project name for the reviewed research memory"
    )
    workforce_operations_dir: Path | None = Field(
        default=None,
        description=(
            "Directory for workforce runs, memory, ledger, DAGs and checkpoints "
            "(default: <data_dir>/workforce)"
        ),
    )
    workforce_max_tasks: int = Field(
        default=12, description="Hard cap on delegated tasks per run (2-32)"
    )
    workforce_max_workers: int = Field(default=4, description="Advisory worker concurrency cap")
    workforce_parallel_limit: int = Field(
        default=2, description="Advisory limit on tasks per parallel group"
    )
    workforce_context_max_bytes: int = Field(
        default=24_000, description="Context budget for one worker task, in bytes"
    )
    workforce_require_approval_for_run: bool = Field(
        default=True, description="A workforce run needs a named human approval before executing"
    )
    workforce_allow_llm: bool = Field(
        default=False,
        description=(
            "Allow an LLM-backed worker executor. Off by default: the deterministic workers "
            "need no model and never invent measurements."
        ),
    )
    workforce_memory_allow_delete: bool = Field(
        default=False,
        description="Allow deleting memory records. Off by default: supersede instead of erasing",
    )
    workforce_memory_require_reason: bool = Field(
        default=True, description="Require a written reason for a memory deletion"
    )
    workforce_memory_retention_days: int | None = Field(
        default=None,
        description="Retention window for superseded memory records (empty = keep indefinitely)",
    )
    workforce_memory_max_records: int = Field(
        default=5000, description="Cap on memory records per project before pruning proposals"
    )
    workforce_memory_confidence_threshold: float = Field(
        default=0.5,
        description=("Below this confidence a model summary cannot be promoted to reviewed memory"),
    )
    workforce_checkpoint_records: int = Field(
        default=50, description="Checkpoint records kept per workforce run"
    )

    # -- Autonomous research workflow (Milestone 10) -----------------------
    workflow_enabled: bool = Field(
        default=True,
        description="Allow sessions to declare a workflow (a declared pipeline, not a prompt)",
    )
    workflow_default: str = Field(
        default="petase_literature_landscape",
        description="Workflow used when a session names none (read-only, no compute)",
    )
    workflow_operations_dir: Path | None = Field(
        default=None,
        description="Directory for dossiers and workflow state (default: <data_dir>/workflow)",
    )
    workflow_max_iterations: int = Field(
        default=3, description="Hard cap on iterations a workflow session may run"
    )
    workflow_max_searches_per_iteration: int = Field(
        default=4, description="Per-iteration search budget (also bounded by the session budget)"
    )
    workflow_max_tool_calls_per_iteration: int = Field(
        default=24, description="Per-iteration tool-call budget for validation/uncertainty calls"
    )
    workflow_max_tokens_per_iteration: int = Field(
        default=0, description="Per-iteration model-token budget (0 = no model tokens)"
    )
    workflow_max_cost_usd_per_iteration: float = Field(
        default=0.0, description="Per-iteration spend cap in USD (0 = no paid calls)"
    )
    workflow_max_wall_time_seconds: int = Field(
        default=900, description="Per-iteration wall clock budget in seconds"
    )
    workflow_max_hpc_jobs_per_iteration: int = Field(
        default=0, description="Per-iteration HPC submission budget (0 = submissions refused)"
    )
    workflow_plateau_iterations: int = Field(
        default=2, description="Consecutive iterations without new science before stopping"
    )
    workflow_stop_without_new_evidence: int = Field(
        default=2, description="Iterations without new evidence before the evidence stop fires"
    )
    workflow_stop_on_repeated_failures: int = Field(
        default=2, description="Repeat count for the same stage failure before stopping"
    )
    workflow_min_verified_evidence: int = Field(
        default=1, description="Minimum verified evidence for a scope to be answerable (>=1)"
    )
    workflow_require_approval: bool = Field(
        default=True, description="A workflow needs a named human approval before it executes"
    )

    # -- Central policy & security layer (Milestone 11) --------------------
    policy_enforce: bool = Field(
        default=True,
        description=(
            "Enforce the central policy engine at tool and service boundaries. "
            "Turning this off is an operator debugging action, never something a prompt "
            "or a document can influence."
        ),
    )
    policy_project: str = Field(
        default="", description="Deployment project scope (empty = any project)"
    )
    policy_allowed_domains: str = Field(
        default="",
        description=(
            "Comma-separated egress allowlist for fetch/browser/remote-MCP tools "
            "(empty = the built-in public literature and structure hosts)"
        ),
    )
    policy_allowed_models: str = Field(
        default="", description="Comma-separated model allowlist (empty = configured providers)"
    )
    policy_allowed_providers: str = Field(
        default="", description="Comma-separated provider allowlist (empty = no provider gate)"
    )
    policy_max_cost_usd: float = Field(
        default=5.0, description="Per-action spend cap enforced by the policy engine"
    )
    policy_max_tokens: int = Field(
        default=200_000, description="Per-action token cap enforced by the policy engine"
    )
    policy_max_compute_minutes: float = Field(
        default=240.0, description="Per-action compute-minute cap enforced by the policy engine"
    )
    policy_allow_remote_mcp_writes: bool = Field(
        default=False, description="Allow writes from remote MCP servers (denied by default)"
    )
    policy_require_authenticated_writes: bool = Field(
        default=True, description="Writes require an authenticated principal"
    )
    policy_audit_path: Path | None = Field(
        default=None,
        description=(
            "Append-only policy decision log (default: <data_dir>/derived/policy/decisions.jsonl)"
        ),
    )

    # -- Evaluation programme (Milestone 12) --------------------------------
    evaluation_dir: Path | None = Field(
        default=None,
        description="Evaluation run store (default: <data_dir>/evaluation)",
    )
    evaluation_suite_path: Path | None = Field(
        default=None,
        description=(
            "Operator-supplied suite file; default is the packaged, versioned suite "
            "(src/enzyme_x/evaluation/data/suite_v1.yaml)"
        ),
    )
    evaluation_default_system: str = Field(
        default="deterministic-baseline",
        description="System used by `enzyme-x eval run` / `benchmark` when none is named",
    )
    evaluation_default_repetitions: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Repetitions per task (replay determinism is measured, not assumed)",
    )
    evaluation_max_cost_usd: float = Field(
        default=1.00,
        ge=0.0,
        description="Refuse a run whose declared per-task spend exceeds this total",
    )
    evaluation_max_compute_minutes: float = Field(
        default=60.0,
        ge=0.0,
        description="Refuse a run whose declared per-task compute exceeds this total",
    )

    # Optional local LLM (OpenAI-compatible). Leave blank to disable.
    llm_base_url: str | None = Field(default=None, description="OpenAI-compatible base URL")
    llm_model: str | None = Field(default=None, description="Model identifier")
    llm_api_key: str | None = Field(default=None, description="Optional API key")
    llm_extra_headers: str | None = Field(
        default=None, description="Optional JSON object string of extra headers"
    )

    # -- Deployment security & operations (Phase 7) --------------------------
    # API keys for network deployments: JSON object {"<key>": "<role>"} with
    # roles readonly < researcher < reviewer < admin. When unset/empty the API
    # runs in local single-user mode (no authentication). Never commit real keys.
    api_keys_json: str | None = Field(
        default=None, description="JSON object mapping API keys to roles (Phase 7)"
    )
    cors_origins: str = Field(
        default="", description="Comma-separated CORS origins (empty = CORS disabled)"
    )
    max_request_bytes: int = Field(
        default=64 * 1024 * 1024, description="Max HTTP request body size in bytes (413 beyond)"
    )
    max_import_bytes: int = Field(
        default=25 * 1024 * 1024, description="Max decoded evidence-import file size in bytes"
    )
    rate_limit_per_minute: int = Field(
        default=600, description="Requests per minute per client IP (0 = disabled)"
    )
    mutation_rate_limit_per_minute: int = Field(
        default=120, description="Mutating requests/min per IP (0 = disabled)"
    )
    trusted_proxies: str = Field(
        default="",
        description=(
            "Comma-separated IPs/CIDRs of reverse proxies whose X-Forwarded-For "
            "is trusted for rate limiting. Empty = trust no proxy (peer IP only)."
        ),
    )
    allow_private_networks: bool = Field(
        default=False,
        description="Allow external retrieval to private/loopback IPs (SSRF guard; default deny)",
    )
    log_format: str = Field(default="text", description="Log format: text | json")

    @model_validator(mode="after")
    def _derive_paths(self) -> Settings:
        # Ensure data_dir exists and derive sub-directories.
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("cache", "raw", "datasets"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)
        for sub_path in (
            Path("derived") / "models",
            Path("derived") / "embeddings",
            Path("derived") / "structures",
            Path("derived") / "feature_sets",
            Path("derived") / "prediction" / "datasets",
            Path("derived") / "prediction" / "models",
            Path("derived") / "prediction" / "runs",
            Path("derived") / "research",
        ):
            (self.data_dir / sub_path).mkdir(parents=True, exist_ok=True)
        # Fail closed on malformed security configuration: a typo must stop
        # startup rather than silently disable authentication or proxy trust.
        if self.api_keys_json:
            self.api_key_roles()
        if self.trusted_proxies:
            self.trusted_proxy_networks()
        return self

    @property
    def database_path(self) -> Path:
        if self.database_url and self.database_url.startswith("sqlite"):
            path_part = self.database_url.split("sqlite:///")[1]
            return Path(path_part).expanduser().resolve()
        return self.data_dir / "enzyme_x.db"

    def api_key_roles(self) -> dict[str, str]:
        """Parse ``api_keys_json`` into {key: normalised_role}; {} = auth disabled.

        Fail closed: non-empty but malformed configuration raises ``ValueError``
        (surfaced at Settings construction / app startup) instead of silently
        disabling authentication.
        """
        if not self.api_keys_json or not self.api_keys_json.strip():
            return {}
        try:
            parsed = json.loads(self.api_keys_json)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ENZYME_X_API_KEYS_JSON is not valid JSON; refusing to start "
                "with authentication misconfigured"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError("ENZYME_X_API_KEYS_JSON must be a JSON object mapping keys to roles")
        roles = {"readonly", "researcher", "reviewer", "admin"}
        out: dict[str, str] = {}
        for key, role in parsed.items():
            role_text = str(role).lower()
            if not str(key):
                raise ValueError("ENZYME_X_API_KEYS_JSON contains an empty API key")
            if role_text not in roles:
                raise ValueError(
                    f"ENZYME_X_API_KEYS_JSON assigns unknown role {role!r} (valid: {sorted(roles)})"
                )
            out[str(key)] = role_text
        return out

    def trusted_proxy_networks(self) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        """Parse ``trusted_proxies`` into networks; malformed entries raise."""
        networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for entry in self.trusted_proxies.split(","):
            entry = entry.strip()
            if not entry:
                continue
            try:
                networks.append(ipaddress.ip_network(entry, strict=False))
            except ValueError as exc:
                raise ValueError(
                    f"ENZYME_X_TRUSTED_PROXIES entry {entry!r} is not a valid IP/CIDR"
                ) from exc
        return tuple(networks)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.data_dir / 'enzyme_x.db'}"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def derived_dir(self) -> Path:
        return self.data_dir / "derived"

    @property
    def protein_models_dir(self) -> Path:
        """Local cache directory for protein model weights (never in Git)."""
        return self.derived_dir / "models"

    @property
    def embeddings_dir(self) -> Path:
        return self.derived_dir / "embeddings"

    @property
    def structures_dir(self) -> Path:
        return self.derived_dir / "structures"

    @property
    def simulation_dir(self) -> Path:
        """Root for simulation runs, caches and exported HPC bundles."""

        return self.derived_dir / "simulation"

    @property
    def simulation_cache_dir(self) -> Path:
        return self.simulation_dir / "cache"

    @property
    def simulation_runs_dir(self) -> Path:
        return self.simulation_dir / "runs"

    @property
    def feature_sets_dir(self) -> Path:
        return self.derived_dir / "feature_sets"

    @property
    def prediction_dir(self) -> Path:
        return self.derived_dir / "prediction"

    @property
    def prediction_datasets_dir(self) -> Path:
        return self.prediction_dir / "datasets"

    @property
    def prediction_models_dir(self) -> Path:
        return self.prediction_dir / "models"

    @property
    def prediction_runs_dir(self) -> Path:
        return self.prediction_dir / "runs"

    @property
    def hpc_operations_path(self) -> Path:
        if self.hpc_operations_dir:
            return Path(self.hpc_operations_dir).expanduser().resolve()
        return self.data_dir / "hpc" / "operations"

    @property
    def ml_operations_path(self) -> Path:
        if self.ml_operations_dir:
            return Path(self.ml_operations_dir).expanduser().resolve()
        return self.data_dir / "artifacts" / "ml_operations"

    @property
    def workflow_path(self) -> Path:
        if self.workflow_operations_dir:
            return Path(self.workflow_operations_dir).expanduser().resolve()
        return self.data_dir / "workflow"

    @property
    def workforce_path(self) -> Path:
        if self.workforce_operations_dir:
            return Path(self.workforce_operations_dir).expanduser().resolve()
        return self.data_dir / "workforce"

    @property
    def research_dir(self) -> Path:
        return self.derived_dir / "research"

    @property
    def harness_dir(self) -> Path:
        return self.derived_dir / "harness"

    @property
    def resolved_harness_checkpoint_dir(self) -> Path:
        return self.harness_checkpoint_dir or (self.harness_dir / "checkpoints")

    @property
    def agent_harness_dir(self) -> Path:
        return self.harness_dir / "agent"

    @property
    def resolved_agent_harness_checkpoint_dir(self) -> Path:
        return self.agent_harness_checkpoint_dir or self.agent_harness_dir

    @property
    def resolved_mcp_audit_path(self) -> Path:
        return self.mcp_audit_path or (self.data_dir / "derived" / "mcp" / "audit.jsonl")

    @property
    def resolved_policy_audit_path(self) -> Path:
        return self.policy_audit_path or (self.data_dir / "derived" / "policy" / "decisions.jsonl")

    @property
    def evaluation_path(self) -> Path:
        """Where evaluation runs live. Stored runs are immutable directories, not rows."""
        return self.evaluation_dir or (self.data_dir / "evaluation")

    @property
    def evaluation_suite_file(self) -> Path | None:
        return Path(self.evaluation_suite_path) if self.evaluation_suite_path else None

    @property
    def policy_allowed_domain_list(self) -> list[str]:
        return [item.strip() for item in self.policy_allowed_domains.split(",") if item.strip()]

    @property
    def policy_allowed_model_list(self) -> list[str]:
        return [item.strip() for item in self.policy_allowed_models.split(",") if item.strip()]

    @property
    def policy_allowed_provider_list(self) -> list[str]:
        return [item.strip() for item in self.policy_allowed_providers.split(",") if item.strip()]

    @property
    def mcp_http_allowed_host_list(self) -> list[str]:
        return [item.strip() for item in self.mcp_http_allowed_hosts.split(",") if item.strip()]

    @property
    def mcp_http_allowed_origin_list(self) -> list[str]:
        return [item.strip() for item in self.mcp_http_allowed_origins.split(",") if item.strip()]

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)

    def llm_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if not self.llm_extra_headers:
            return headers
        import json

        try:
            parsed = json.loads(self.llm_extra_headers)
            if isinstance(parsed, dict):
                headers.update({str(k): str(v) for k, v in parsed.items()})
        except (ValueError, TypeError):
            pass
        return headers

    def model_dump_public(self) -> dict[str, Any]:
        """Return settings safe to log (no secrets)."""
        data = self.model_dump()
        for secret in ("llm_api_key", "ncbi_api_key", "semantic_scholar_api_key"):
            data.pop(secret, None)
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached settings (used by tests)."""
    get_settings.cache_clear()
