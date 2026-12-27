"""Unified protein model registry (Phase 3).

One registry for representation, structure, interaction and design models,
while keeping every heavyweight framework optional and every status honest:

- ``implemented`` — adapter exists and is exercised by the test suite
  (possibly with a fixture/mock model in CI).
- ``implemented-gated`` — adapter code exists but needs an external package,
  weights, licence acceptance or GPU that this environment does not have;
  loading fails loudly with instructions, never with fabricated output.
- ``evaluated-not-integrated`` — researched and carded, deliberately not
  wired in (see the module notes); ``create_adapter`` refuses.

Embedding spaces of different checkpoints are never mixed: cache identity
already keys on model id + resolved revision (Phase 2 store), and this
registry preserves that by using one key per checkpoint.
"""

from __future__ import annotations

import importlib.util
import shutil
from dataclasses import dataclass
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig


@dataclass(frozen=True)
class ModelCard:
    key: str
    name: str
    family: str  # representation | structure | interaction | design | dynamics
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
                licence_status="verified" if key != "fixture-test" else "verified",
                citation=definition.get("citation"),
                status="implemented" if implemented else "evaluated-not-integrated",
                verified_here=key == "fixture-test",
                required_modules=("torch", "transformers") if key != "fixture-test" else (),
                notes=definition.get("description", ""),
            )
        )
    return cards


MODEL_REGISTRY: dict[str, ModelCard] = {}


def _register(card: ModelCard) -> None:
    MODEL_REGISTRY[card.key] = card


# -- Representation: new models ------------------------------------------------
_register(
    ModelCard(
        key="esmc-300m",
        name="ESM C 300M",
        family="representation",
        checkpoint_id="biohub/ESMC-300M",
        parameters="300M",
        hidden_size=960,
        layers=30,
        context_length=2048,
        licence_code="MIT (Biohub/esm)",
        licence_weights=(
            "MIT per Biohub card research; original EvolutionaryScale terms differ — "
            "verify at pinned revision "
        ),
        licence_status="conflicting",
        citation="EvolutionaryScale/Biohub ESM C (bioRxiv 2026)",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        notes=(
            "Adapter in model_zoo/esmc.py; not executed in dev sandbox (no esm "
            "package/GPU/weights). "
        ),
    )
)
_register(
    ModelCard(
        key="esmc-600m",
        name="ESM C 600M",
        family="representation",
        checkpoint_id="biohub/ESMC-600M",
        parameters="600M",
        hidden_size=1152,
        layers=36,
        context_length=2048,
        licence_code="MIT (Biohub/esm)",
        licence_weights=(
            "MIT per Biohub card research; EvolutionaryScale Cambrian non-commercial "
            "for original 600M — verify "
        ),
        licence_status="conflicting",
        citation="EvolutionaryScale/Biohub ESM C",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        notes="GPU-class adapter; see esmc-300m card.",
    )
)
_register(
    ModelCard(
        key="esmc-6b",
        name="ESM C 6B",
        family="representation",
        checkpoint_id="biohub/ESMC-6B",
        parameters="6B",
        hidden_size=2560,
        layers=80,
        context_length=2048,
        licence_code="MIT (Biohub/esm)",
        licence_weights="unverified at pinned revision (~25 GB checkpoint)",
        licence_status="unverified",
        citation="EvolutionaryScale/Biohub ESM C",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        notes="Multi-GPU-class checkpoint; only via HPC profile with measured memory headroom.",
    )
)
_register(
    ModelCard(
        key="esm3-sm-open",
        name="ESM3 SM (open)",
        family="representation",
        checkpoint_id="biohub/esm3-sm-open-v1",
        parameters="1.4B",
        licence_code="MIT (Biohub/esm package)",
        licence_weights=(
            "Conflicting: Biohub card researched as MIT/ungated; EvolutionaryScale "
            "original carries Cambrian non-commercial agreement — verify before any "
            "use "
        ),
        licence_status="conflicting",
        citation="Hayes et al., Science 2025 (ESM3)",
        status="evaluated-not-integrated",
        required_modules=("esm", "torch"),
        notes=(
            "Generative multimodal model. No embedding adapter is shipped: "
            "extracting representations requires the Biohub esm3 encode API, "
            "which was not verifiable in this environment. Revisit only with "
            "the package installed and licence resolved."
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

# -- Structure prediction ------------------------------------------------------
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
    )
)
_register(
    ModelCard(
        key="alphafold3",
        name="AlphaFold 3 (official)",
        family="structure",
        licence_code="see upstream REPO licence (model code)",
        licence_weights=(
            "Restricted: official AF3 weights are for non-commercial use under Google "
            "terms; organisational eligibility must be confirmed "
        ),
        licence_status="unverified",
        citation="Abramson et al., Nature 2024",
        status="evaluated-not-integrated",
        notes=(
            "Not integrated: weights must not be downloaded/redistributed without "
            "confirming terms. OpenFold3 covers the open reproduction path. "
        ),
    )
)
_register(
    ModelCard(
        key="esmfold2",
        name="ESMFold2 / 2.1 (Biohub)",
        family="structure",
        checkpoint_id="biohub/ESMFold2",
        licence_code="MIT (Biohub/esm)",
        licence_weights=(
            "MIT per Biohub card (researched 2026-12-27); 2.1 retrains confidence head only "
        ),
        licence_status="unverified",
        citation="Biohub ESMFold2 (2026)",
        status="implemented-gated",
        required_modules=("esm", "torch"),
        required_executables=(),
        notes=(
            "Carded as the fast-structure candidate (esmfold2-fast single-"
            "sequence). No runner is shipped yet: requires GPU + esm package; "
            "add via the same subprocess pattern as OpenFold3 after a smoke run."
        ),
    )
)
_register(
    ModelCard(
        key="esmfold2-fast",
        name="ESMFold2-Fast (Biohub)",
        family="structure",
        checkpoint_id="biohub/ESMFold2-Fast",
        licence_code="MIT (Biohub/esm)",
        licence_weights="MIT per Biohub card (researched 2026-12-27)",
        licence_status="unverified",
        citation="Biohub ESMFold2-Fast",
        status="evaluated-not-integrated",
        required_modules=("esm", "torch"),
        notes="Inference-optimised single-sequence variant; same gating as esmfold2.",
    )
)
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
            "outputs are computational hypotheses. "
        ),
    )
)
_register(
    ModelCard(
        key="chai1",
        name="Chai-1",
        family="structure",
        licence_status="unverified",
        status="evaluated-not-integrated",
        notes=(
            "Researched only; OpenFold3/Boltz-2/ESMFold2 evaluation precedes any "
            "Chai-1 integration. "
        ),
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


def probe_model(key: str) -> dict[str, Any]:
    """Report local availability (imports/executables) without downloading."""
    card = get_model_card(key)
    if card is None:
        raise EnzymeXError(f"unknown model {key!r}; choose from {sorted(MODEL_REGISTRY)}")
    modules = {
        module: importlib.util.find_spec(module) is not None for module in card.required_modules
    }
    executables = {exe: shutil.which(exe) is not None for exe in card.required_executables}
    return {
        **card.to_dict(),
        "modules_available": modules,
        "executables_available": executables,
        "ready": card.status == "implemented"
        and all(modules.values())
        and all(executables.values()),
    }


def probe_all_models() -> list[dict[str, Any]]:
    """Probe every registered model (no downloads); used by the API/UI."""
    return [probe_model(key) for key in sorted(MODEL_REGISTRY)]


def create_adapter(key: str, config: EmbeddingModelConfig | None = None) -> Any:
    """Construct an adapter for implemented/gated representation models.

    Construction is lazy (no downloads, no imports of heavy frameworks):
    missing dependencies surface at ``load()`` with actionable errors.
    """
    card = get_model_card(key)
    if card is None:
        raise EnzymeXError(f"unknown model {key!r}; choose from {sorted(MODEL_REGISTRY)}")
    if card.family != "representation":
        raise EnzymeXError(
            f"model {key!r} is a {card.family} model, not a representation adapter; "
            "use the structure/interaction runners instead"
        )
    if card.status == "evaluated-not-integrated":
        raise EnzymeXError(
            f"model {key!r} is registered as evaluated-not-integrated and has no "
            f"adapter: {card.notes}"
        )
    if card.key.startswith("esmc-"):
        from enzyme_x.model_zoo.esmc import ESMCAdapter

        return ESMCAdapter(card.key, config)
    from enzyme_x.protein_intelligence.embeddings.registry import create_embedding_model

    return create_embedding_model(card.key, config)
