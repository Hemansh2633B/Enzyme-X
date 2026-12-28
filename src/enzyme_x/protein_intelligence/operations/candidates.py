"""Gated candidate design for existing PET-degrading-enzyme research targets.

Design is the one place where plausible-looking output could be mistaken for a
validated enzyme, so this module is a *gate*, not a generator:

1. **Scope.** Only variants of targets that already have an experimentally reported
   polymer-material measurement qualify. A homologue, a family assignment or a
   predicted structure is not enough, and a target without polymer evidence is
   rejected with the reason.
2. **Approved task definition.** Work must name one of the curated definitions
   (:data:`APPROVED_TASK_DEFINITIONS`), which fixes the allowed operations, the
   variant and mutation ceilings and the model set.
3. **Constraints.** Mutations are parsed explicitly, bounded, restricted to the
   standard alphabet and forbidden at annotated active-site positions.
4. **Human review.** A plan is ``awaiting_human_review`` until a named reviewer
   supplies a reference and a rationale; only then may it be executed through the
   model gateway, and the outputs remain hypotheses.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.core.schemas import NormalizedModel
from enzyme_x.protein_intelligence.operations.artifacts import utcnow_iso
from enzyme_x.protein_intelligence.operations.semantics import ClaimClass
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
)

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
SITE_KEYS = (
    "active_site",
    "active_sites",
    "binding_site",
    "binding_sites",
    "site",
    "metal_binding",
)
_MUTATION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d{1,4})([ACDEFGHIKLMNPQRSTVWY])$")


class DesignScopeError(EnzymeXError):
    """Base class for a refused design request."""

    reason = "design_refused"


class DesignScopeViolation(DesignScopeError):
    reason = "out_of_scope"


class DesignConstraintError(DesignScopeError):
    reason = "constraint_violated"


class DesignApprovalRequired(DesignScopeError):
    reason = "approval_required"


@dataclass(frozen=True)
class DesignTaskDefinition:
    """One approved, versioned definition of what design work may be attempted."""

    key: str
    version: str
    description: str
    allowed_operations: tuple[str, ...]
    allowed_models: tuple[str, ...]
    max_sequence_variants: int
    max_mutations_per_variant: int
    requires_experimental_polymer_evidence: bool = True
    requires_human_review: bool = True
    review_steps: tuple[str, ...] = (
        "confirm the target has a polymer-material measurement",
        "confirm each mutation is outside annotated active-site positions",
        "confirm the variant count is within the definition",
        "record reviewer, reference and rationale before execution",
    )
    limitations: tuple[str, ...] = (
        "Generated sequences are hypotheses; they are not validated enzymes.",
        "Design output must be expressed, assayed on a defined PET material and compared "
        "against the parent enzyme before any functional claim.",
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "version": self.version,
            "description": self.description,
            "allowed_operations": list(self.allowed_operations),
            "allowed_models": list(self.allowed_models),
            "max_sequence_variants": self.max_sequence_variants,
            "max_mutations_per_variant": self.max_mutations_per_variant,
            "requires_experimental_polymer_evidence": (self.requires_experimental_polymer_evidence),
            "requires_human_review": self.requires_human_review,
            "review_steps": list(self.review_steps),
            "limitations": list(self.limitations),
        }


APPROVED_TASK_DEFINITIONS: dict[str, DesignTaskDefinition] = {
    "petase-variant-redesign-v1": DesignTaskDefinition(
        key="petase-variant-redesign-v1",
        version="1.0.0",
        description=(
            "Conservative sequence variants of an existing, experimentally characterised "
            "PET-degrading enzyme: inverse folding on the parent backbone plus fold-back "
            "checking. No de-novo scaffolds and no new targets."
        ),
        allowed_operations=("proteinmpnn_sequence_design", "boltz2_fold_back"),
        allowed_models=("nim-proteinmpnn", "nim-boltz2"),
        max_sequence_variants=8,
        max_mutations_per_variant=5,
    ),
}


class MutationSpec(NormalizedModel):
    """One explicit substitution, 1-indexed against the parent sequence."""

    position: int = Field(ge=1)
    from_residue: str
    to_residue: str
    notation: str

    @property
    def claim_class(self) -> ClaimClass:
        return ClaimClass.GENERATED_HYPOTHESIS


class TargetEvidence(NormalizedModel):
    """What qualifies a target for design, stated explicitly."""

    protein_id: str
    identifier: str
    accession: str | None = None
    sequence_length: int | None = None
    experiment_count: int = 0
    polymer_measurement_count: int = 0
    material_categories: dict[str, int] = Field(default_factory=dict)
    qualifying_experiment_ids: list[str] = Field(default_factory=list)
    note: str = (
        "Qualification requires at least one experimentally reported measurement on a "
        "polymer PET material."
    )


class DesignApproval(NormalizedModel):
    """A human decision to execute one plan."""

    reviewer: str = Field(min_length=2, max_length=200)
    reference: str = Field(min_length=3, max_length=200)
    rationale: str = Field(min_length=10, max_length=2000)
    approved_at: str = Field(default_factory=utcnow_iso)


class DesignPlan(NormalizedModel):
    """A reviewable, constrained plan — never a generated sequence."""

    plan_id: str
    task_definition: str
    task_version: str
    target: TargetEvidence
    mutations: list[MutationSpec] = Field(default_factory=list)
    status: str = "awaiting_human_review"
    rationale: str
    constraints: dict[str, Any] = Field(default_factory=dict)
    required_review_steps: list[str] = Field(default_factory=list)
    approval: DesignApproval | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utcnow_iso)


def parse_mutations(mutations: Sequence[str]) -> list[MutationSpec]:
    """Parse ``A45G``-style substitutions; malformed input is refused outright."""
    if len(mutations) != len(set(mutations)):
        raise DesignConstraintError("duplicate mutations were supplied")
    parsed: list[MutationSpec] = []
    for raw in mutations:
        match = _MUTATION_RE.match(str(raw).strip().upper())
        if not match:
            raise DesignConstraintError(
                f"mutation {raw!r} is not of the form <from><position><to> using standard "
                "amino acids (for example A45G)"
            )
        from_residue, position, to_residue = match.groups()
        if from_residue == to_residue:
            raise DesignConstraintError(f"mutation {raw!r} does not change the residue")
        parsed.append(
            MutationSpec(
                position=int(position),
                from_residue=from_residue,
                to_residue=to_residue,
                notation=f"{from_residue}{position}{to_residue}",
            )
        )
    return sorted(parsed, key=lambda item: item.position)


def annotated_site_positions(annotations: Mapping[str, Any] | None) -> list[int]:
    """Residue positions a stored source annotates as a site (1-indexed)."""
    if not annotations:
        return []
    positions: set[int] = set()
    for key in SITE_KEYS:
        value = annotations.get(key)
        positions.update(_positions_from(value))
    return sorted(positions)


def _positions_from(value: Any) -> set[int]:
    positions: set[int] = set()
    if value is None:
        return positions
    items = value if isinstance(value, list) else [value]
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            positions.add(item)
        elif isinstance(item, str):
            positions.update(int(match) for match in re.findall(r"\d{1,4}", item))
        elif isinstance(item, Mapping):
            for key in ("position", "start", "residue_number", "residue", "index"):
                raw = item.get(key)
                if isinstance(raw, int) and not isinstance(raw, bool):
                    positions.add(raw)
                elif isinstance(raw, str) and raw.strip().isdigit():
                    positions.add(int(raw.strip()))
    return positions


def _polymer_evidence(experiments: Sequence[Any]) -> tuple[int, dict[str, int], list[str]]:
    categories: dict[str, int] = {}
    qualifying: list[str] = []
    polymer = 0
    for experiment in experiments:
        category = str(getattr(experiment, "material_category", "unknown") or "unknown")
        categories[category] = categories.get(category, 0) + 1
        if category == "polymer":
            polymer += 1
            if str(getattr(experiment, "evidence_status", "")) == "experimental":
                qualifying.append(str(experiment.id))
    return polymer, dict(sorted(categories.items())), qualifying


def evaluate_design_target(
    service: Any,
    identifier: str,
    definition: DesignTaskDefinition,
) -> TargetEvidence:
    """Decide whether a target may be designed against, with the reason if not."""
    protein = service.get_protein(identifier)
    sequence = normalize_sequence_for_analysis(protein.sequence)
    from enzyme_x.database.repositories import ExperimentRepository  # noqa: PLC0415

    experiments = list(
        ExperimentRepository(service.repo.session).list(protein_id=protein.id, limit=500)
    )
    polymer, categories, qualifying = _polymer_evidence(experiments)
    evidence = TargetEvidence(
        protein_id=protein.id,
        identifier=identifier,
        accession=protein.uniprot_accession,
        sequence_length=len(sequence) if sequence else protein.sequence_length,
        experiment_count=len(experiments),
        polymer_measurement_count=polymer,
        material_categories=categories,
        qualifying_experiment_ids=qualifying[:10],
    )
    if not sequence:
        raise DesignScopeViolation(
            f"{identifier}: no sequence is stored, so no variant can be defined"
        )
    if definition.requires_experimental_polymer_evidence and not qualifying:
        raise DesignScopeViolation(
            f"{identifier}: design is limited to targets with an experimentally reported "
            "polymer-material measurement; "
            + (
                f"found {polymer} polymer measurement(s) but none marked experimental"
                if polymer
                else "no polymer-material measurement is stored"
            )
            + f" (stored material categories: {categories})"
        )
    return evidence


def build_design_plan(
    service: Any,
    identifier: str,
    *,
    task_definition: str,
    mutations: Sequence[str],
    rationale: str,
    approval: DesignApproval | None = None,
) -> DesignPlan:
    """Build a constrained plan for one approved definition (no generation)."""
    definition = APPROVED_TASK_DEFINITIONS.get(task_definition)
    if definition is None:
        raise DesignScopeError(
            f"{task_definition!r} is not an approved design task definition; approved "
            f"definitions are {sorted(APPROVED_TASK_DEFINITIONS)}"
        )
    if len(str(rationale).strip()) < 20:
        raise DesignConstraintError(
            "a rationale of at least 20 characters is required for a design plan"
        )
    protein = service.get_protein(identifier)
    evidence = evaluate_design_target(service, identifier, definition)
    parsed = parse_mutations(mutations)

    length = evidence.sequence_length or 0
    for mutation in parsed:
        if mutation.position > length:
            raise DesignConstraintError(
                f"{mutation.notation}: position {mutation.position} is outside the "
                f"{length}-residue sequence"
            )
    if len(parsed) > definition.max_mutations_per_variant:
        raise DesignConstraintError(
            f"{len(parsed)} mutations exceed the {definition.max_mutations_per_variant} "
            f"allowed by {definition.key} v{definition.version}"
        )
    sites = annotated_site_positions(getattr(protein, "annotations", None))
    clashes = [mutation for mutation in parsed if mutation.position in sites]
    if clashes:
        raise DesignConstraintError(
            "mutations at annotated site positions are not permitted: "
            + ", ".join(mutation.notation for mutation in clashes)
        )

    sequence = normalize_sequence_for_analysis(protein.sequence) or ""
    for mutation in parsed:
        observed = sequence[mutation.position - 1]
        if observed != mutation.from_residue:
            raise DesignConstraintError(
                f"{mutation.notation}: the parent sequence has {observed} at position "
                f"{mutation.position}, not {mutation.from_residue}"
            )

    status = "approved" if approval is not None else "awaiting_human_review"
    if approval is None and not definition.requires_human_review:
        status = "approved"
    return DesignPlan(
        plan_id=f"design-{evidence.protein_id[:8]}-{definition.key}-v{definition.version}",
        task_definition=definition.key,
        task_version=definition.version,
        target=evidence,
        mutations=parsed,
        status=status,
        rationale=rationale.strip(),
        constraints={
            "max_sequence_variants": definition.max_sequence_variants,
            "max_mutations_per_variant": definition.max_mutations_per_variant,
            "forbidden_positions": sites,
            "allowed_models": list(definition.allowed_models),
            "allowed_operations": list(definition.allowed_operations),
        },
        required_review_steps=list(definition.review_steps),
        approval=approval,
        provenance={
            "task_definition": definition.key,
            "task_version": definition.version,
            "decision": "planning_only_no_execution",
            "basis": "experimental polymer-material measurements stored in this deployment",
        },
        warnings=(
            ["a human reviewer must approve this plan before execution"] if approval is None else []
        ),
        limitations=list(definition.limitations),
    )


def require_approved(plan: DesignPlan) -> None:
    """Execution gate: no approval, no run."""
    if plan.status != "approved" or plan.approval is None:
        raise DesignApprovalRequired(
            f"design plan {plan.plan_id} has not been approved by a named reviewer "
            f"(status: {plan.status})"
        )


def build_sequence_design_requests(plan: DesignPlan, *, input_pdb: str) -> list[dict[str, Any]]:
    """Construct typed ProteinMPNN requests for an *approved* plan.

    The requests still go through the model gateway, which enforces the declared
    PET scope, licence and deployment policy; nothing is executed here.
    """
    require_approved(plan)
    definition = APPROVED_TASK_DEFINITIONS.get(plan.task_definition)
    if definition is None:  # pragma: no cover - guarded at planning time
        raise DesignScopeError(f"{plan.task_definition!r} is no longer an approved task")
    if "proteinmpnn_sequence_design" not in definition.allowed_operations:
        raise DesignScopeViolation(f"{definition.key} does not permit sequence design")
    operations: list[dict[str, Any]] = []
    for index in range(definition.max_sequence_variants):
        operations.append(
            {
                "operation": "proteinmpnn_sequence_design",
                "model_key": "nim-proteinmpnn",
                "project_scope": "pet_degradation",
                "design_rationale": plan.rationale,
                "input_pdb": input_pdb,
                "num_seq_per_target": 1,
                "sampling_temp": 0.1,
                "variant_index": index,
                "plan_id": plan.plan_id,
                "claim_class": ClaimClass.GENERATED_HYPOTHESIS.value,
                "approval_reference": plan.approval.reference if plan.approval else None,
            }
        )
    return operations


def describe_definitions() -> list[dict[str, Any]]:
    return [definition.to_dict() for definition in APPROVED_TASK_DEFINITIONS.values()]


__all__ = [
    "APPROVED_TASK_DEFINITIONS",
    "DesignApproval",
    "DesignApprovalRequired",
    "DesignConstraintError",
    "DesignPlan",
    "DesignScopeError",
    "DesignScopeViolation",
    "DesignTaskDefinition",
    "MutationSpec",
    "TargetEvidence",
    "annotated_site_positions",
    "build_design_plan",
    "build_sequence_design_requests",
    "describe_definitions",
    "evaluate_design_target",
    "parse_mutations",
    "require_approved",
]
