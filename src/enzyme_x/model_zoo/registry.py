"""Unified protein model registry (Sprint 2/3).

One typed registry covers representation, structure, interaction,
design, provider and external-tool components while keeping every
heavyweight framework optional and every status honest:

- ``implemented`` — adapter/runner exists and is exercised by the test
  suite (possibly with a fixture/mock model in CI).
- ``implemented-gated`` — adapter code exists but needs an external
  package, executable, weights, licence acceptance, API configuration
  or GPU that this environment does not have; use fails loudly with
  instructions, never with fabricated output.
- ``evaluated-not-integrated`` — researched and carded, deliberately not
  wired in; ``create_adapter`` refuses.
- ``api-only`` — reachable only through a configured provider (e.g.
  BioNeMo NIM); no local checkpoint is integrated.

Licensing is recorded separately for code and weights
(``licence_code`` vs ``licence_weights``) because they frequently
differ — see docs/models/MODEL_LICENSING_REGISTER.md for the verified
register. Embedding spaces of different checkpoints are never mixed:
cache identity keys on model id + resolved revision + layer/pooling/
precision (see model_zoo/storage/cache.py and the Phase 2 store).

``probe_model`` reports local availability (imports, executables,
provider configuration presence) without downloading anything and
without ever reading secret values.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass, field
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig


@dataclass(frozen=True)
class ModelCard:
    key: str
    name: str
    family: str  # representation | structure | interaction | design | provider | tool | dynamics
    checkpoint_id: str | None = None
    parameters: str | None = None
    hidden_size: int | None = None
    layers: int | None = None
    context_length: int | None = None
    licence_code: str | None = None
    licence_weights: str | None = None
    licence_status: str = "unverified"  # verified | unverified | conflicting
    citation: str | None = None
    status: str = "evaluated-not-integrated"
    verified_here: bool = False
    required_modules: tuple[str, ...] = ()
    required_executables: tuple[str, ...] = ()
    notes: str = ""
    # Sprint 2/3 typed-interface fields (all optional, additive).
    task: str | None = None
    access_mode: str | None = None  # local | subprocess | provider | hosted
    adapter_hint: str | None = None  # where the typed adapter/runner lives
    pip_extra: str | None = None  # pyproject optional-dependency group
    install_hint: str | None = None
    resource_estimate: str | None = None
    input_modes: tuple[str, ...] = field(default_factory=tuple)
    output_modes: tuple[str, ...] = field(default_factory=tuple)
    supports_batching: bool | None = None
    deterministic_seeds: bool = False
    requires_auth: bool = False
    auth_env_var: str | None = None  # env var NAME only, never a value
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "family": self.family,
            "checkpoint_id": self.checkpoint_id,
            "parameters": self.parameters,
            "hidden_size": self.hidden_size,
            "layers": self.layers,
            "context_length": self.context_length,
            "licence_code": self.licence_code,
            "licence_weights": self.licence_weights,
            "licence_status": self.licence_status,
            "citation": self.citation,
            "status": self.status,
            "verified_here": self.verified_here,
            "required_modules": list(self.required_modules),
            "required_executables": list(self.required_executables),
            "notes": self.notes,
            "task": self.task,
            "access_mode": self.access_mode,
            "adapter_hint": self.adapter_hint,
            "pip_extra": self.pip_extra,
            "install_hint": self.install_hint,
            "resource_estimate": self.resource_estimate,
            "input_modes": list(self.input_modes),
            "output_modes": list(self.output_modes),
            "supports_batching": self.supports_batching,
            "deterministic_seeds": self.deterministic_seeds,
            "requires_auth": self.requires_auth,
            "auth_env_var": self.auth_env_var,
            "source_url": self.source_url,
        }


def _existing_representation_cards() -> list[ModelCard]:
    from enzyme_x.protein_intelligence.embeddings.registry import MODEL_DEFINITIONS

    cards: list[ModelCard] = []
    for key, definition in MODEL_DEFINITIONS.items():
        implemented = bool(definition.get("implemented"))
        cards.append(
            ModelCard(
                key=key,
                name=definition["model_name"],
                family="representation",
                checkpoint_id=definition["model_id"],
                parameters=definition.get("parameters"),
                hidden_size=definition.get("hidden_size"),
                layers=definition.get("layers"),
                licence_code=definition.get("licence"),
                licence_weights=definition.get("licence"),
                licence_status="verified",
                citation=definition.get("citation"),
                status="implemented" if implemented else "evaluated-not-integrated",
                verified_here=key == "fixture-test",
                required_modules=(("torch", "transformers") if key != "fixture-test" else ()),
                notes=definition.get("description", ""),
                task="embedding",
                access_mode="local",
                adapter_hint="enzyme_x.protein_intelligence.embeddings",
                input_modes=("sequence",),
                output_modes=("pooled_embedding", "residue_embeddings"),
                supports_batching=True,
            )
        )
    return cards


MODEL_REGISTRY: dict[str, ModelCard] = {}


def _register(card: ModelCard) -> None:
    MODEL_REGISTRY[card.key] = card


# -- Representation: ESMC (Biohub) ---------------------------------------------
for _key, _name, _params, _hidden, _layers, _notes in (
    (
        "esmc-300m",
        "ESM C 300M",
        "300M",
        960,
        30,
        "CPU-runnable flagship-small checkpoint; adapter in "
        "model_zoo/embeddings/esmc.py (Biohub EsmcForMaskedLM path + legacy SDK fallback).",
    ),
    (
        "esmc-600m",
        "ESM C 600M",
        "600M",
        1152,
        36,
        "GPU-class checkpoint; same adapter/path as esmc-300m.",
    ),
    (
        "esmc-6b",
        "ESM C 6B",
        "6B",
        2560,
        80,
        "Multi-GPU-class checkpoint (~25 GB); also the ESMFold2 trunk. "
        "Only via HPC profile with measured memory headroom.",
    ),
):
    _register(
        ModelCard(
            key=_key,
            name=_name,
            family="representation",
            checkpoint_id=f"biohub/ESMC-{_params}",
            parameters=_params,
            hidden_size=_hidden,
            layers=_layers,
            context_length=2048,
            licence_code="MIT (Biohub/esm)",
            licence_weights="MIT (biohub/* Hugging Face checkpoint)",
            licence_status="verified",
            citation="Biohub ESM C (2026), https://github.com/Biohub/esm",
            status="implemented-gated",
            required_modules=("esm", "torch"),
            notes=_notes,
            task="embedding",
            access_mode="local",
            adapter_hint="enzyme_x.model_zoo.embeddings.esmc.ESMCAdapter",
            pip_extra="esm",
            install_hint=(
                "pip install 'esm>=3' in an isolated environment; see MODEL_INSTALLATION.md"
            ),
            resource_estimate=(
                "300M: CPU OK / ~2 GB; 600M: GPU ~4 GB; 6B: GPU ~25 GB"
                if _params != "300M"
                else "CPU OK (seconds for short sequences) / GPU ~1.5 GB"
            ),
            input_modes=("sequence",),
            output_modes=("pooled_embedding", "residue_embeddings"),
            supports_batching=True,
            source_url="https://github.com/Biohub/esm",
        )
    )

# -- Representation/design: ESM3 ------------------------------------------------
_register(
    ModelCard(
        key="esm3-open",
        name="ESM3 (open, local)",
        family="design",
        checkpoint_id="esm3-open",
        parameters="1.4B-class open variant",
        licence_code="MIT (Biohub/esm package)",
        licence_weights="MIT (esm3-open open weights)",
        licence_status="verified",
        citation="Hayes et al., Science 2025 (ESM3)",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        notes=(
            "Generative multimodal model. Only the locally-runnable MIT "
            "esm3-open variant is wired (adapter in model_zoo/design/esm3.py). "
            "Larger ESM3 variants are hosted-only under non-commercial terms "
            "and are NOT integrated. Generated sequences/tracks are hypotheses "
            "(evidence_class=generated_hypothesis), never measurements/labels."
        ),
        task="sequence_generation+embedding",
        access_mode="local",
        adapter_hint="enzyme_x.model_zoo.design.esm3.ESM3Adapter",
        pip_extra="esm",
        input_modes=("sequence", "masked_sequence"),
        output_modes=("pooled_embedding", "generated_sequence_hypothesis"),
        deterministic_seeds=True,
        source_url="https://github.com/Biohub/esm",
    )
)
_register(
    ModelCard(
        key="esm3-sm-open",
        name="ESM3 SM (open) [legacy alias]",
        family="representation",
        checkpoint_id="biohub/esm3-sm-open-v1",
        parameters="1.4B",
        licence_code="MIT (Biohub/esm package)",
        licence_weights=(
            "Conflicting: Biohub card researched as MIT/ungated; EvolutionaryScale "
            "original carries Cambrian non-commercial agreement — verify before any use"
        ),
        licence_status="conflicting",
        citation="Hayes et al., Science 2025 (ESM3)",
        status="evaluated-not-integrated",
        required_modules=("esm", "torch"),
        notes=(
            "Legacy alias kept for API compatibility. The supported local path "
            "is the `esm3-open` gated card above; hosted ESM3 variants remain "
            "excluded (non-commercial, API-only)."
        ),
    )
)
_register(
    ModelCard(
        key="amplify",
        name="AMPLIFY (BioNeMo)",
        family="representation",
        checkpoint_id=None,
        licence_status="unverified",
        citation="AMPLIFY (2024/2025)",
        status="evaluated-not-integrated",
        required_modules=("torch",),
        notes=(
            "No suitable permissively-licensed open checkpoint was confirmed "
            "during research; BioNeMo NIM deployment is documented as a "
            "future HPC integration path (docs/hpc/ARCHITECTURE.md), not code."
        ),
    )
)

# -- Structure prediction --------------------------------------------------------
_register(
    ModelCard(
        key="openfold3",
        name="OpenFold3",
        family="structure",
        licence_code="Apache-2.0",
        licence_weights="Apache-2.0 (weights distributed with setup_openfold)",
        licence_status="verified",
        citation="Ahdritz et al. (OpenFold3)",
        status="implemented",
        required_executables=("run_openfold",),
        notes="Existing subprocess runner in protein_intelligence/structure_prediction.py.",
        task="structure_prediction",
        access_mode="subprocess",
        adapter_hint="enzyme_x.protein_intelligence.structure_prediction.predict_structure_openfold3",
        input_modes=("sequence", "msa", "ligand_smiles"),
        output_modes=("mmcif", "confidence_json"),
        deterministic_seeds=True,
    )
)
_register(
    ModelCard(
        key="alphafold3",
        name="AlphaFold 3 (official)",
        family="structure",
        licence_code="Apache-2.0 (google-deepmind/alphafold3)",
        licence_weights=(
            "AlphaFold 3 Model Parameters Terms of Use — request-gated, "
            "non-commercial research use; never bundled/redistributed by Enzyme-X"
        ),
        licence_status="verified",
        citation="Abramson et al., Nature 2024",
        status="implemented-gated",
        notes=(
            "Isolated-environment runner only: drives a user-supplied official "
            "checkout (run_alphafold.py) with operator-held parameters, genetic "
            "databases and a CC>=8.0 GPU. Implemented in "
            "model_zoo/structure/alphafold3.py + structure_prediction runner; "
            "OpenFold3 remains the open default path."
        ),
        task="structure_prediction",
        access_mode="subprocess",
        adapter_hint="enzyme_x.model_zoo.structure.alphafold3.AlphaFold3Adapter",
        install_hint=(
            "Clone official repo, request parameters under WEIGHTS_TERMS_OF_USE.md, "
            "provision DBs+GPU; set ENZYME_X_ALPHAFOLD3_PATH/_MODEL_DIR/_DB_DIR"
        ),
        resource_estimate=(
            "GPU CC>=8.0 (80 GB class for 5120 tokens); up to ~1 TB DB disk; >=64 GB RAM"
        ),
        input_modes=("sequence", "msa", "dna", "rna", "ligand_ccd", "ligand_smiles"),
        output_modes=("mmcif", "confidence_json", "ranking_scores_csv"),
        deterministic_seeds=True,
        source_url="https://github.com/google-deepmind/alphafold3",
    )
)
_register(
    ModelCard(
        key="esmfold2",
        name="ESMFold2 / 2.1 (Biohub)",
        family="structure",
        checkpoint_id="biohub/ESMFold2",
        parameters="ESMC-6B trunk + diffusion head",
        licence_code="MIT (Biohub/esm)",
        licence_weights="MIT (biohub/ESMFold2 checkpoint)",
        licence_status="verified",
        citation="Biohub ESMFold2 (2026), https://github.com/Biohub/esm",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        notes=(
            "MSA-conditioned all-atom complex predictor (2.1 retrains only the "
            "confidence head). Adapter in model_zoo/structure/esmfold2.py; "
            "~26 GB checkpoint; GPU recommended (CPU possible, ~25 GB RAM)."
        ),
        task="structure_prediction",
        access_mode="local",
        adapter_hint="enzyme_x.model_zoo.structure.esmfold2.ESMFold2Adapter",
        pip_extra="esm",
        resource_estimate="~26 GB weights; GPU 14-80 GB VRAM by target size",
        input_modes=("sequence", "msa", "dna", "rna", "ligand_ccd", "ligand_smiles"),
        output_modes=("mmcif", "plddt", "ptm", "iptm"),
        deterministic_seeds=True,
        source_url="https://github.com/Biohub/esm",
    )
)
_register(
    ModelCard(
        key="esmfold2-fast",
        name="ESMFold2-Fast (Biohub)",
        family="structure",
        checkpoint_id="biohub/ESMFold2-Fast",
        parameters="ESMC-6B trunk + diffusion head",
        licence_code="MIT (Biohub/esm)",
        licence_weights="MIT (biohub/ESMFold2-Fast checkpoint)",
        licence_status="verified",
        citation="Biohub ESMFold2-Fast (2026)",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        notes=(
            "Single-sequence throughput variant (no MSA reader); default "
            "ESMFold2 entry point in Enzyme-X. Hosted equivalent "
            "(esmfold2-fast-2026-05) needs a Biohub API key and is not wired."
        ),
        task="structure_prediction",
        access_mode="local",
        adapter_hint="enzyme_x.model_zoo.structure.esmfold2.ESMFold2Adapter",
        pip_extra="esm",
        resource_estimate="~26 GB weights; single-sequence mode ~10x faster than MSA mode",
        input_modes=("sequence", "ligand_smiles"),
        output_modes=("mmcif", "plddt", "ptm", "iptm"),
        deterministic_seeds=True,
        source_url="https://github.com/Biohub/esm",
    )
)
_register(
    ModelCard(
        key="esmfold",
        name="ESMFold v1 (legacy)",
        family="structure",
        licence_status="unverified",
        status="evaluated-not-integrated",
        notes=(
            "Legacy single-sequence folder (fair-esm `esm.pretrained.esmfold_v1`). "
            "Superseded by ESMFold2; deliberately not integrated — use "
            "esmfold2/esmfold2-fast or OpenFold3 instead."
        ),
    )
)

# -- Interaction hypotheses ---------------------------------------------------------
_register(
    ModelCard(
        key="boltz2",
        name="Boltz-2",
        family="interaction",
        licence_code="MIT",
        licence_weights="MIT",
        licence_status="verified",
        citation="Passaro et al. (Boltz-2, 2025)",
        status="implemented",
        required_executables=("boltz",),
        notes=(
            "Existing runner in protein_intelligence/interactions.py; affinity "
            "outputs are computational hypotheses (soluble-oligomer binding "
            "only — never polymer-degradation evidence)."
        ),
        task="interaction_prediction",
        access_mode="subprocess",
        adapter_hint="enzyme_x.protein_intelligence.interactions.predict_interaction",
        input_modes=("sequence", "partner_sequence", "ligand_smiles"),
        output_modes=("mmcif", "confidence_json", "affinity_json"),
        deterministic_seeds=True,
    )
)
_register(
    ModelCard(
        key="chai1",
        name="Chai-1",
        family="interaction",
        checkpoint_id="chai_lab==0.6.1 (weights auto-download)",
        licence_code="Apache-2.0 (chaidiscovery/chai-lab)",
        licence_weights="Apache-2.0 (weights distributed with the package)",
        licence_status="verified",
        citation="Chai Discovery (Chai-1 technical report, 2024)",
        status="implemented-gated",
        required_executables=("chai-lab",),
        notes=(
            "Gated CLI adapter in model_zoo/interaction/chai1.py "
            "(`chai-lab fold` FASTA in/out). Linux + CUDA/bf16 GPU required. "
            "Outputs are complex-structure hypotheses, evaluated alongside "
            "Boltz-2/OpenFold3 — never a replacement without measured evidence."
        ),
        task="interaction_prediction",
        access_mode="subprocess",
        adapter_hint="enzyme_x.model_zoo.interaction.chai1.Chai1Adapter",
        pip_extra="chai",
        install_hint="pip install chai_lab==0.6.1 in an isolated environment",
        resource_estimate=(
            "GPU CUDA+bf16 (A100/H100 80 GB recommended; 24-48 GB for small complexes)"
        ),
        input_modes=("sequence", "partner_sequence", "ligand_smiles", "dna", "rna"),
        output_modes=("mmcif", "aggregate_scores_json"),
        deterministic_seeds=True,
        source_url="https://github.com/chaidiscovery/chai-lab",
    )
)

# -- Providers (BioNeMo NIMs) --------------------------------------------------------
for _key, _label in (("bionemo-esm2", "ESM-2"), ("bionemo-esm1nv", "ESM1nv")):
    _register(
        ModelCard(
            key=_key,
            name=f"BioNeMo {_label} (NIM provider)",
            family="provider",
            licence_status="unverified",
            status="api-only",
            notes=(
                "Remote inference via a BioNeMo NIM container or the hosted "
                "BioNeMo API. Endpoint from ENZYME_X_BIONEMO_ENDPOINT; API key "
                "read from the env var named by ENZYME_X_BIONEMO_API_KEY_ENV "
                "(default NGC_API_KEY) at call time — never stored. Native "
                "local adapters remain primary; provider outputs are "
                "deployment-labelled."
            ),
            task="embedding",
            access_mode="provider",
            adapter_hint="enzyme_x.model_zoo.providers.bionemo.BioNeMoProvider",
            requires_auth=True,
            auth_env_var="NGC_API_KEY",
            input_modes=("sequence",),
            output_modes=("pooled_embedding", "residue_embeddings"),
            supports_batching=False,
            source_url="https://docs.nvidia.com/bionemo-framework",
        )
    )

# -- BioNeMo NIM gateway (Milestone 5) ----------------------------------------------
# Cards for the catalogued NIMs whose typed adapters live in
# enzyme_x.model_zoo.gateway.adapters. Status stays honest: a NIM whose contract
# is verified and whose adapter exists is "api-only" (remote inference only), and
# a NIM we deliberately did not wire stays "evaluated-not-integrated".
from enzyme_x.model_zoo.gateway.licensing import licence_record as _nim_licence_record  # noqa: E402
from enzyme_x.model_zoo.gateway.nim_catalog import list_nim_specs as _list_nim_specs  # noqa: E402

# Model-weight licences verified in docs/models/MODEL_LICENSING_REGISTER.md.
_NIM_VERIFIED_WEIGHTS = {"nim-boltz2", "nim-openfold3"}

_NIM_TASK = {
    "embedding": "embedding",
    "msa": "msa",
    "structure": "structure_prediction",
    "complex": "interaction_prediction",
    "candidate_generation": "sequence_generation",
    "genomics": "genome_generation",
}
_NIM_INPUT_MODES = {
    "embedding": ("sequence",),
    "msa": ("sequence",),
    "structure": ("sequence", "a3m_alignment", "cif_template"),
    "complex": ("protein_sequence", "ligand_smiles", "ligand_ccd", "a3m_alignment"),
    "candidate_generation": ("pdb_backbone", "contig_dsl"),
    "genomics": ("dna_sequence",),
}
_NIM_OUTPUT_MODES = {
    "embedding": ("pooled_embedding", "residue_embeddings"),
    "msa": ("a3m_alignment", "msa_metrics_json"),
    "structure": ("cif", "pdb", "confidence_scores_json"),
    "complex": ("mmcif", "predicted_affinity_json"),
    "candidate_generation": ("pdb", "fasta", "sequence_scores_json"),
    "genomics": ("generated_dna",),
}
for _spec in _list_nim_specs():
    if _spec.key in MODEL_REGISTRY:
        # bionemo-esm2 already has a provider card above; the gateway path is
        # documented in docs/models/NIM_GATEWAY.md rather than duplicated here.
        continue
    _capability = _spec.capability.value
    _wired = _spec.integrated and _spec.verification == "verified_docs"
    _nim_notes = [
        f"{_spec.display_name} {_spec.nim_version}, endpoint {_spec.endpoint_path} "
        "(hosted adds the /v1 prefix).",
        f"Contract verified against the NIM documentation on {_spec.verified_on}: {_spec.doc_url}",
        "Endpoint and secret name come from the environment at call time "
        "(ENZYME_X_NIM_SELF_HOSTED_ENDPOINT / ENZYME_X_NIM_HOSTED_ENDPOINT, "
        "ENZYME_X_NIM_API_KEY_ENV); the secret value is never stored.",
        "Outputs are computational predictions or generated hypotheses and never "
        "experimental measurements.",
    ]
    if _spec.scope:
        _nim_notes.append(
            f"Gated to the {_spec.scope} research scope (ENZYME_X_PET_DESIGN_SCOPE_ENABLED=true)."
        )
    if not _spec.integrated:
        _nim_notes.append(f"Deliberately not wired: {_spec.blocked_reason}")
    _register(
        ModelCard(
            key=_spec.key,
            name=_spec.display_name,
            family="provider",
            licence_code="NVIDIA NIM container terms (NVIDIA AI Enterprise / NGC)",
            licence_weights=_spec.weights_licence,
            licence_status="verified" if _spec.key in _NIM_VERIFIED_WEIGHTS else "unverified",
            citation=_nim_licence_record(_spec).citation,
            status="api-only" if _wired else "evaluated-not-integrated",
            notes=" ".join(_nim_notes),
            task=_NIM_TASK.get(_capability),
            access_mode="provider",
            adapter_hint="enzyme_x.model_zoo.gateway.adapters",
            pip_extra=None,
            install_hint=(f"NIM container: {_spec.container}" if _spec.integrated else None),
            resource_estimate=(
                f"server-side GPU ~{_spec.gpu_vram_gb:.0f} GB VRAM"
                if _spec.gpu_vram_gb
                else "server-side GPU"
            ),
            input_modes=_NIM_INPUT_MODES.get(_capability, ("sequence",)),
            output_modes=_NIM_OUTPUT_MODES.get(_capability, ("json",)),
            supports_batching=False,
            deterministic_seeds=True,
            requires_auth=True,
            auth_env_var="NGC_API_KEY",
            source_url=_spec.doc_url,
        )
    )

# -- Design / dynamics (isolated research tracks, never default pipeline) -----
for _key, _name, _notes in (
    (
        "rfdiffusion",
        "RFdiffusion",
        "Backbone generation research track. Isolated, optional; outputs are "
        "computational hypotheses, never synthesis-ready constructs.",
    ),
    (
        "rfd4-proteina",
        "RFD4-Proteina",
        "Generative protein modelling research track; evaluate only after "
        "representation/structure baselines.",
    ),
    (
        "proteinmpnn",
        "ProteinMPNN",
        "Sequence-design scoring research track; possible future use for "
        "computational sequence comparison only.",
    ),
    (
        "ligandmpnn",
        "LigandMPNN",
        "Ligand-context sequence design research track; requires justified ligand "
        "context, PET polymer surfaces are out of scope.",
    ),
):
    _register(
        ModelCard(
            key=_key,
            name=_name,
            family="design",
            licence_status="unverified",
            status="evaluated-not-integrated",
            notes=_notes,
        )
    )
_register(
    ModelCard(
        key="molecular-dynamics",
        name="Molecular dynamics (GROMACS/OpenMM)",
        family="dynamics",
        required_executables=("gmx",),
        licence_status="unverified",
        status="evaluated-not-integrated",
        notes=(
            "Feasibility-gated (docs/science/STRUCTURAL_ANALYSIS.md): no "
            "validated PET-oligomer force-field setup exists in this project; "
            "do not run MD until substrate parametrisation is justified."
        ),
    )
)

# -- External structural-bioinformatics tools ------------------------------------
for _key, _name, _exe, _licence, _notes in (
    (
        "mmseqs2",
        "MMseqs2",
        "mmseqs",
        "MIT",
        "Sequence clustering/search (already used for leakage-safe splits). "
        "Runner/parsers in protein_intelligence/structures/tools.py reuse the "
        "Phase 3 clustering implementation.",
    ),
    (
        "foldseek",
        "Foldseek",
        "foldseek",
        "GPL-3.0 (steineggerlab/foldseek)",
        "Structural similarity search (3Di+AA). Gated binary; parsers in "
        "structures/tools.py, search in structures/search.py.",
    ),
    (
        "dssp",
        "DSSP (mkdssp)",
        "mkdssp",
        "GPL-3.0 (cmbi/dssp)",
        "Secondary-structure assignment. Gated binary (dssp/mkdssp probed).",
    ),
    (
        "freesasa",
        "FreeSASA",
        "freesasa",
        "MIT (FreeSASA/freesasa)",
        "Solvent-accessible surface area. Gated binary.",
    ),
    (
        "hmmer",
        "HMMER (hmmscan)",
        "hmmscan",
        "HMMER licence (BSD-style; EddyRivasLab/hmmer)",
        "Profile-HMM annotation (e.g. Pfam) via hmmscan tblout parsing.",
    ),
    (
        "interproscan",
        "InterProScan",
        "interproscan.sh",
        "Apache-2.0 (interproscan; member databases have own terms)",
        "Integrated signature annotation. Gated external install (Java + DBs).",
    ),
):
    _register(
        ModelCard(
            key=_key,
            name=_name,
            family="tool",
            licence_code=_licence,
            licence_weights="n/a (tool)",
            licence_status="verified",
            status="implemented" if _key == "mmseqs2" else "implemented-gated",
            required_executables=(_exe,),
            notes=_notes,
            task="structural_bioinformatics_tool",
            access_mode="subprocess",
            adapter_hint="enzyme_x.protein_intelligence.structures.tools",
            input_modes=("sequence", "structure_file"),
            output_modes=("tsv", "json"),
        )
    )

for _card in _existing_representation_cards():
    if _card.key not in MODEL_REGISTRY:
        _register(_card)


def list_model_cards(*, family: str | None = None) -> list[ModelCard]:
    cards = list(MODEL_REGISTRY.values())
    if family:
        cards = [c for c in cards if c.family == family]
    return cards


def get_model_card(key: str) -> ModelCard | None:
    return MODEL_REGISTRY.get(key.lower())


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _provider_configured(card: ModelCard) -> bool:
    """Boolean-only configuration check (never reads secret *values*
    beyond presence, never exposes them).

    Providers need an endpoint + key env var; the AlphaFold 3 runner
    needs an operator-supplied checkout + parameters directory. Both are
    reported honestly as not-ready until configured.
    """
    if card.key == "alphafold3":
        return bool(
            os.environ.get("ENZYME_X_ALPHAFOLD3_PATH")
            and os.environ.get("ENZYME_X_ALPHAFOLD3_MODEL_DIR")
        )
    if card.key.startswith("nim-"):
        # Gateway NIMs: a self-hosted container needs only an endpoint; the hosted
        # service needs the endpoint plus a credential. Generative NIMs also need
        # the declared research scope, and unverified contracts stay unconfigured.
        if card.status == "evaluated-not-integrated":
            return False
        if card.key in {"nim-proteinmpnn", "nim-rfdiffusion"} and not _env_flag(
            "ENZYME_X_PET_DESIGN_SCOPE_ENABLED"
        ):
            return False
        self_hosted = os.environ.get("ENZYME_X_NIM_SELF_HOSTED_ENDPOINT")
        hosted = os.environ.get("ENZYME_X_NIM_HOSTED_ENDPOINT")
        nim_key_env = os.environ.get("ENZYME_X_NIM_API_KEY_ENV") or "NGC_API_KEY"
        return bool(self_hosted) or bool(hosted and os.environ.get(nim_key_env))
    if card.family != "provider":
        return True
    endpoint = os.environ.get("ENZYME_X_BIONEMO_ENDPOINT")
    key_env_name = os.environ.get("ENZYME_X_BIONEMO_API_KEY_ENV") or card.auth_env_var
    key_present = bool(key_env_name and os.environ.get(key_env_name))
    return bool(endpoint) and key_present


def probe_model(key: str) -> dict[str, Any]:
    """Report local availability (imports/executables) without downloading."""
    card = get_model_card(key)
    if card is None:
        raise EnzymeXError(f"unknown model {key!r}; choose from {sorted(MODEL_REGISTRY)}")
    modules = {
        module: importlib.util.find_spec(module) is not None for module in card.required_modules
    }
    executables = {exe: shutil.which(exe) is not None for exe in card.required_executables}
    # DSSP ships under two binary names; report either as available.
    if card.key == "dssp":
        dssp_found = executables.get("mkdssp", False) or shutil.which("dssp") is not None
        executables["dssp"] = dssp_found
    deps_satisfied = all(modules.values()) and all(executables.values())
    configured = _provider_configured(card)
    usable_status = card.status in {"implemented", "implemented-gated"} or (
        card.status == "api-only" and configured
    )
    return {
        **card.to_dict(),
        "modules_available": modules,
        "executables_available": executables,
        "deps_satisfied": deps_satisfied,
        "configured": configured,
        "ready": bool(deps_satisfied and usable_status and configured),
    }


def probe_all_models() -> list[dict[str, Any]]:
    """Probe every registered model (no downloads); used by the API/UI."""
    return [probe_model(key) for key in sorted(MODEL_REGISTRY)]


def _settings_or_none() -> Any:
    try:
        from enzyme_x.config import get_settings

        return get_settings()
    except Exception:  # noqa: BLE001
        return None


def create_adapter(key: str, config: EmbeddingModelConfig | None = None) -> Any:
    """Construct an adapter/handle for implemented/gated models.

    Construction is lazy (no downloads, no heavy imports): missing
    dependencies surface at ``load()``/first use with actionable errors.
    Structure/interaction models executed by DB-bound runners
    (OpenFold3, Boltz-2) intentionally refuse here and name the runner —
    see protein_intelligence.structure_prediction / .interactions.
    """
    card = get_model_card(key)
    if card is None:
        raise EnzymeXError(f"unknown model {key!r}; choose from {sorted(MODEL_REGISTRY)}")
    if card.status == "evaluated-not-integrated":
        raise EnzymeXError(
            f"model {key!r} is registered as evaluated-not-integrated and has no "
            f"adapter: {card.notes}"
        )
    if card.key.startswith("esmc-"):
        from enzyme_x.model_zoo.esmc import ESMCAdapter

        return ESMCAdapter(card.key, config)
    if card.key == "esm3-open":
        from enzyme_x.model_zoo.design.esm3 import ESM3Adapter

        return ESM3Adapter(config)
    if card.family == "provider":
        from enzyme_x.model_zoo.providers.bionemo import BioNeMoProvider

        return BioNeMoProvider(card.key, config)
    if card.key in {"esmfold2", "esmfold2-fast"}:
        from enzyme_x.model_zoo.structure.esmfold2 import ESMFold2Adapter

        device = (config.device if config and config.device else None) or "cuda"
        return ESMFold2Adapter(
            card.key,
            device=device,
            model_id=(config.model_id if config and config.model_id != card.key else None),
            revision=config.revision if config else None,
        )
    if card.key == "alphafold3":
        from enzyme_x.model_zoo.structure.alphafold3 import AlphaFold3Adapter

        settings = _settings_or_none()
        return AlphaFold3Adapter(
            checkout_path=getattr(settings, "alphafold3_path", None),
            model_dir=getattr(settings, "alphafold3_model_dir", None),
            db_dir=getattr(settings, "alphafold3_db_dir", None),
        )
    if card.key == "chai1":
        from enzyme_x.model_zoo.interaction.chai1 import Chai1Adapter

        settings = _settings_or_none()
        return Chai1Adapter(executable=getattr(settings, "chai_lab_path", None))
    if card.family == "representation":
        from enzyme_x.protein_intelligence.embeddings.registry import create_embedding_model

        return create_embedding_model(card.key, config)
    if card.key == "openfold3":
        raise EnzymeXError(
            "model 'openfold3' is executed by the DB-bound runner "
            "enzyme_x.protein_intelligence.structure_prediction."
            "predict_structure_openfold3, not a zoo adapter"
        )
    if card.key == "boltz2":
        raise EnzymeXError(
            "model 'boltz2' is executed by the DB-bound runner "
            "enzyme_x.protein_intelligence.interactions.predict_interaction, "
            "not a zoo adapter"
        )
    raise EnzymeXError(
        f"model {key!r} (family={card.family!r}, status={card.status!r}) has no "
        f"constructible adapter; see adapter_hint={card.adapter_hint!r}"
    )
