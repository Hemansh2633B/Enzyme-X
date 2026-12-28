"""The catalogue of reusable workflow types.

A workflow type is a *declared pipeline*: which stages run, which inputs it needs, which
specialist roles it delegates to, which approvals it must collect and what would count as
success. The runner reads the definition; nothing in a workflow is improvised at run time.

Ten types ship here because the questions they answer genuinely differ. A literature
landscape does not need a GPU approval; a representation ablation does. Adding a type is a
code change with a test, not a prompt change — that is the point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from enzyme_x.workflow.contracts import WorkflowDefinitionView
from enzyme_x.workflow.semantics import (
    ApprovalKind,
    UnknownWorkflowError,
    WorkflowStage,
    WorkflowType,
    ordered,
)

STAGE = WorkflowStage


@dataclass(frozen=True)
class WorkflowDefinition:
    """One reusable pipeline."""

    key: WorkflowType
    title: str
    question: str
    description: str
    stages: tuple[WorkflowStage, ...]
    success_criteria: tuple[str, ...]
    out_of_scope: tuple[str, ...] = ()
    questions: tuple[tuple[str, str], ...] = ()
    requires: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    approvals: tuple[ApprovalKind, ...] = (ApprovalKind.RUN,)
    executes_compute: bool = False
    include_literature: bool = True
    include_ml: bool = False
    include_hpc: bool = False
    dossier_sections: tuple[str, ...] = field(
        default=(
            "objective_and_scope",
            "dates_and_versions",
            "findings",
            "observations",
            "predictions",
            "quantitative_results",
            "artifacts",
            "failed_operations",
            "contradictions_and_limitations",
            "outstanding_questions",
            "recommended_next_experiments",
            "approvals_required",
        )
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "stages", ordered(list(self.stages)))
        for input_name in self.requires:
            if input_name in self.optional:
                raise ValueError(f"{self.key.value}: {input_name} is both required and optional")
        if (
            self.executes_compute
            and self.include_hpc
            and (ApprovalKind.HPC_SUBMISSION not in self.approvals)
        ):
            raise ValueError(f"{self.key.value}: HPC work needs an hpc_submission approval")
        if (
            self.executes_compute
            and self.include_ml
            and ApprovalKind.ML_TRAINING not in self.approvals
        ):
            raise ValueError(f"{self.key.value}: training needs an ml_training approval")
        if ApprovalKind.RUN not in self.approvals:
            raise ValueError(f"{self.key.value}: every workflow needs the run approval")
        if self.executes_compute and STAGE.EXECUTION not in self.stages:
            raise ValueError(f"{self.key.value}: executes_compute needs an execution stage")
        if not self.executes_compute and STAGE.EXECUTION in self.stages:
            raise ValueError(
                f"{self.key.value}: declares an execution stage but no compute to execute"
            )
        if STAGE.APPROVAL in self.stages and STAGE.EXECUTION not in self.stages:
            raise ValueError(f"{self.key.value}: an approval stage without execution is pointless")
        if STAGE.SCOPE not in self.stages or STAGE.SYNTHESIS not in self.stages:
            raise ValueError(
                f"{self.key.value}: every workflow starts at scope and ends in synthesis"
            )

    def view(self) -> WorkflowDefinitionView:
        return WorkflowDefinitionView(
            key=self.key,
            title=self.title,
            question=self.question,
            requires=list(self.requires),
            stages=list(self.stages),
            roles=list(self.roles),
            approvals=list(self.approvals),
            executes_compute=self.executes_compute,
            success_criteria=list(self.success_criteria),
            dossier_sections=list(self.dossier_sections),
        )


_READ_ONLY_TAIL = (
    STAGE.CRITIQUE,
    STAGE.SYNTHESIS,
    STAGE.SCORECARD,
    STAGE.ITERATION_DECISION,
)

_EVIDENCE_HEAD = (
    STAGE.SCOPE,
    STAGE.EVIDENCE_AUDIT,
    STAGE.GAP_IDENTIFICATION,
    STAGE.DISCOVERY,
    STAGE.VERIFICATION,
)

_EXPERIMENT = (
    STAGE.SCOPE,
    STAGE.EVIDENCE_AUDIT,
    STAGE.DATASET_MODEL_AUDIT,
    STAGE.HYPOTHESES,
    STAGE.EXPERIMENT_DESIGN,
    STAGE.APPROVAL,
    STAGE.EXECUTION,
    STAGE.VALIDATION,
    *_READ_ONLY_TAIL,
)

_DEFINITIONS: tuple[WorkflowDefinition, ...] = (
    WorkflowDefinition(
        key=WorkflowType.PETASE_LITERATURE_LANDSCAPE,
        title="PETase literature landscape",
        question="Which PET-hydrolysing claims are already supported by a citable source?",
        description=(
            "Map the ingested and newly discovered literature for PET degradation, stage the "
            "measurements it reports, verify them against the records, and say where the "
            "evidence stops."
        ),
        stages=(
            *_EVIDENCE_HEAD,
            STAGE.PROTEIN_DOSSIER,
            STAGE.HYPOTHESES,
            *_READ_ONLY_TAIL,
        ),
        success_criteria=(
            "at least one verified claim per endpoint named in scope",
            "every finding carries a DOI/PMID or an internal evidence id",
            "contradictory measurements are listed rather than averaged",
        ),
        out_of_scope=(
            "new experiments",
            "model training",
            "anything inferred beyond the abstracts",
        ),
        questions=(
            (
                "Which PETase measurements are reported for this objective?",
                "No citable measurement is found for any target in scope.",
            ),
            (
                "Do independent sources agree on the reported activity?",
                "Two sources report incompatible values with no stated difference in conditions.",
            ),
        ),
        optional=("protein", "target"),
        roles=("literature_scientist", "evidence_curator", "protein_scientist", "auditor"),
        include_literature=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.CANDIDATE_ENZYME_EVIDENCE_AUDIT,
        title="Candidate enzyme evidence audit",
        question="Is the evidence behind this candidate strong enough to act on?",
        description=(
            "Audit one candidate enzyme: which claims exist, on what substrate, under which "
            "conditions, with which units, and which of them are unverified or contradictory."
        ),
        stages=(*_EVIDENCE_HEAD, STAGE.PROTEIN_DOSSIER, *_READ_ONLY_TAIL),
        success_criteria=(
            "each staged claim has a source locator and a unit",
            "every eligibility refusal is quoted, not paraphrased",
            "the audit names what is missing to promote the candidate",
        ),
        out_of_scope=("training", "submission", "changing a claim's status without a reviewer"),
        questions=(
            (
                "What do the sources claim about this candidate, and with what provenance?",
                "The candidate has no source-backed measurement for the declared endpoint.",
            ),
        ),
        requires=("protein",),
        optional=("target",),
        roles=("evidence_curator", "literature_scientist", "protein_scientist", "auditor"),
        include_literature=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.SINGLE_PROTEIN_DOSSIER,
        title="Single-protein dossier",
        question="What is known about this protein, and what is merely predicted?",
        description=(
            "Build a dossier for one protein from records: sequence, structures, assays, "
            "homologues and model predictions, with the predicted parts labelled as predicted."
        ),
        stages=(
            STAGE.SCOPE,
            STAGE.EVIDENCE_AUDIT,
            STAGE.DISCOVERY,
            STAGE.VERIFICATION,
            STAGE.PROTEIN_DOSSIER,
            STAGE.DATASET_MODEL_AUDIT,
            *_READ_ONLY_TAIL,
        ),
        success_criteria=(
            "the dossier separates measured facts from structure/sequence-derived ones",
            "every structure reference carries a PDB id or an explicit absence note",
            "homologue claims are labelled as sequence similarity, not function",
        ),
        out_of_scope=("wet-lab validation", "design", "annotating function from similarity alone"),
        questions=(
            (
                "Which records describe this protein directly?",
                "The protein has no record beyond its sequence entry.",
            ),
            (
                "Where do sequence-derived claims outrun the available measurements?",
                "Every functional claim in the dossier is backed by a measurement.",
            ),
        ),
        requires=("protein",),
        optional=("target",),
        roles=("protein_scientist", "evidence_curator", "auditor"),
        include_literature=False,
    ),
    WorkflowDefinition(
        key=WorkflowType.SEQUENCE_STRUCTURE_FAMILY_COMPARISON,
        title="Sequence/structure family comparison",
        question="How do the family members differ, and what does the difference actually rest on?",
        description=(
            "Compare one protein against its sequence/structure family: identity, coverage, "
            "structures, and the claims attached to each member."
        ),
        stages=(
            STAGE.SCOPE,
            STAGE.EVIDENCE_AUDIT,
            STAGE.DISCOVERY,
            STAGE.VERIFICATION,
            STAGE.PROTEIN_DOSSIER,
            STAGE.HYPOTHESES,
            *_READ_ONLY_TAIL,
        ),
        success_criteria=(
            "each comparison states the alignment/coverage it rests on",
            "family membership is never used as evidence of activity",
            "differences are reported with their denominator (how many members were compared)",
        ),
        out_of_scope=(
            "phylogenetic claims beyond the compared records",
            "activity inference by homology",
        ),
        questions=(
            (
                "Which members of this family have records in the project?",
                "No family member beyond the query protein has records.",
            ),
        ),
        requires=("protein",),
        optional=("target",),
        roles=("protein_scientist", "literature_scientist", "auditor"),
        include_literature=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.DATASET_QUALITY_INVESTIGATION,
        title="Experimental dataset quality investigation",
        question="Is this dataset fit for the declared endpoint, and where could it leak?",
        description=(
            "Audit one dataset version: endpoint mapping, coverage, exclusions, duplicates, "
            "leakage risk and what the numbers cannot support."
        ),
        stages=(
            STAGE.SCOPE,
            STAGE.EVIDENCE_AUDIT,
            STAGE.DATASET_MODEL_AUDIT,
            STAGE.HYPOTHESES,
            *_READ_ONLY_TAIL,
        ),
        success_criteria=(
            "the audit reports counts with their denominator (rows in vs rows used)",
            "every leakage finding names the shared key",
            "the verdict is pass/fail/insufficient, never 'probably fine'",
        ),
        out_of_scope=("training", "editing the dataset", "relaxing the leakage check"),
        questions=(
            (
                "Does this dataset version leak the locked test partition?",
                "No shared protein cluster, scaffold or measurement id crosses the partition.",
            ),
            (
                "Does every row map to a declared endpoint?",
                "Rows exist whose endpoint or unit cannot be mapped.",
            ),
        ),
        requires=("dataset",),
        optional=("target",),
        roles=("dataset_scientist", "auditor"),
        include_literature=False,
    ),
    WorkflowDefinition(
        key=WorkflowType.REPRESENTATION_ABLATION,
        title="Representation/feature ablation study",
        question="Does this representation actually help, against the declared baseline?",
        description=(
            "Plan and (with approval) run a bounded ablation on an audited dataset, then "
            "report the metric with its seeds and denominator against the baseline."
        ),
        stages=_EXPERIMENT,
        success_criteria=(
            "the ablation compares against the declared baseline on the same split",
            "every metric states its seed count and uncertainty",
            "no result is reported when training was refused or unavailable",
        ),
        out_of_scope=(
            "relaxing the split or leakage rules",
            "unapproved training",
            "cherry-picked seeds",
        ),
        questions=(
            (
                "Does the representation improve the metric over the baseline?",
                "The metric is unchanged or worse than the baseline across the declared seeds.",
            ),
        ),
        requires=("dataset",),
        optional=("target", "workload"),
        roles=("dataset_scientist", "ml_scientist", "auditor"),
        approvals=(ApprovalKind.RUN, ApprovalKind.ML_TRAINING),
        executes_compute=True,
        include_literature=False,
        include_ml=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.UNCERTAINTY_ROBUSTNESS_AUDIT,
        title="Uncertainty and robustness audit",
        question="How wide is the uncertainty, and does the model survive a domain shift?",
        description=(
            "Audit calibration and robustness for one target: conformal width, seed spread, "
            "out-of-domain behaviour and what the numbers do not cover."
        ),
        stages=_EXPERIMENT,
        success_criteria=(
            "uncertainty is reported as a width with its coverage level",
            "robustness is reported per subset with the subset size",
            "the audit states where the model has no validation at all",
        ),
        out_of_scope=(
            "claiming production readiness",
            "unapproved training",
            "widening intervals silently",
        ),
        questions=(
            (
                "Is the reported uncertainty calibrated on held-out data?",
                "Empirical coverage falls outside the nominal interval on the held-out set.",
            ),
        ),
        requires=("dataset",),
        optional=("target",),
        roles=("ml_scientist", "dataset_scientist", "auditor"),
        approvals=(ApprovalKind.RUN, ApprovalKind.ML_TRAINING),
        executes_compute=True,
        include_literature=False,
        include_ml=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.ACTIVE_LEARNING_COMPARISON,
        title="Active-learning strategy comparison",
        question="Which acquisition strategy buys the most information per measurement?",
        description=(
            "Compare two acquisition strategies on the same audited dataset and budget, and "
            "report the difference with its uncertainty instead of a single winner."
        ),
        stages=_EXPERIMENT,
        success_criteria=(
            "both strategies get the same measurement budget",
            "the comparison reports a difference with uncertainty, not just a winner",
            "the recommendation names what would falsify it",
        ),
        out_of_scope=("spending an unbounded budget", "comparing across different splits"),
        questions=(
            (
                "Does strategy A outperform strategy B at equal budget?",
                "The difference between strategies is within the reported uncertainty.",
            ),
        ),
        requires=("dataset",),
        optional=("target",),
        roles=("ml_scientist", "dataset_scientist", "auditor"),
        approvals=(ApprovalKind.RUN, ApprovalKind.ML_TRAINING),
        executes_compute=True,
        include_literature=False,
        include_ml=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.NEW_MEASUREMENT_PRIORITISATION,
        title="New measurement prioritisation",
        question="Which measurement would reduce uncertainty the most, and why that one?",
        description=(
            "Rank candidate measurements by expected information gain from the existing "
            "records only. Produces a prioritised list and the reason; it measures nothing."
        ),
        stages=(
            STAGE.SCOPE,
            STAGE.EVIDENCE_AUDIT,
            STAGE.DATASET_MODEL_AUDIT,
            STAGE.HYPOTHESES,
            STAGE.EXPERIMENT_DESIGN,
            *_READ_ONLY_TAIL,
        ),
        success_criteria=(
            "each recommendation names the uncertainty it would reduce",
            "the ranking states what it cannot know without the measurement",
            "no measurement is reported (none was made)",
        ),
        out_of_scope=("running the measurement", "claiming a gain that was not observed"),
        questions=(
            (
                "Which unmeasured condition carries the largest uncertainty?",
                "No candidate differs in expected information gain.",
            ),
        ),
        optional=("dataset", "target"),
        roles=("ml_scientist", "dataset_scientist", "literature_scientist", "auditor"),
        include_literature=True,
        include_ml=True,
    ),
    WorkflowDefinition(
        key=WorkflowType.REPRODUCIBILITY_REPLICATION_AUDIT,
        title="Reproducibility and result replication audit",
        question="Can this result be reproduced from the records, or only re-read?",
        description=(
            "Replay a result from its records: manifest, checksums, seeds, environment and "
            "metric definitions. Read-only: it cannot re-run a job without a new approval."
        ),
        stages=(
            STAGE.SCOPE,
            STAGE.EVIDENCE_AUDIT,
            STAGE.DATASET_MODEL_AUDIT,
            STAGE.VALIDATION,
            *_READ_ONLY_TAIL,
        ),
        success_criteria=(
            "every claim in the audited result maps to a record or a manifest entry",
            "missing checksums are listed, not assumed",
            "the audit distinguishes not-reproducible from not-attempted",
        ),
        out_of_scope=("re-running unapproved jobs", "editing recorded results"),
        questions=(
            (
                "Does the recorded result carry the provenance needed to replay it?",
                "A metric has no run id, seed list or dataset version behind it.",
            ),
        ),
        optional=("target",),
        roles=("auditor", "evidence_curator", "ml_scientist"),
        include_literature=False,
    ),
)

_BY_KEY: dict[WorkflowType, WorkflowDefinition] = {item.key: item for item in _DEFINITIONS}

if len(_BY_KEY) != len(_DEFINITIONS):  # pragma: no cover - construction guard
    raise RuntimeError("duplicate workflow keys in the catalogue")


def catalog() -> tuple[WorkflowDefinition, ...]:
    """Every workflow type, in declaration order."""

    return _DEFINITIONS


def definition(key: WorkflowType | str) -> WorkflowDefinition:
    """Look a workflow up, refusing unknown keys with a typed error."""

    try:
        resolved = key if isinstance(key, WorkflowType) else WorkflowType(str(key))
    except ValueError as exc:
        raise UnknownWorkflowError(
            f"unknown workflow {key!r}; known: {sorted(item.value for item in WorkflowType)}"
        ) from exc
    return _BY_KEY[resolved]


def is_known(key: str) -> bool:
    try:
        WorkflowType(key)
    except ValueError:
        return False
    return True


def catalog_view() -> list[WorkflowDefinitionView]:
    return [item.view() for item in _DEFINITIONS]


def default_workflow() -> WorkflowDefinition:
    """The workflow used when an operator names none: read-only, no compute."""

    return _BY_KEY[WorkflowType.PETASE_LITERATURE_LANDSCAPE]
