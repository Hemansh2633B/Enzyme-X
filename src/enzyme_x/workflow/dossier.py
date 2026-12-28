"""Dossier assembly, rendering and export.

The dossier is built from **records**, not from prose: verified claims, applied experiments,
workforce worker reports (with their citations and tool executions), validation output and
the workflow's own stage ledger. If a section has nothing to report it says so; it never
fills the gap with a plausible sentence.

Two rules are enforced while assembling rather than afterwards:

* a metric arriving without run ids, seeds or a denominator is *discarded* and reported as a
  failed operation, because a number nobody can trace is worse than no number;
* a claim from a model summary stays a hypothesis; only verified claims and staged
  proposals with evidence become findings.

Export writes JSON (the canonical artifact, checksummed) next to a Markdown rendering of the
same object, and refuses to overwrite a dossier whose checksum differs.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.database.models import Experiment, Publication
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.workflow.contracts import (
    ApprovalRequest,
    ArtifactRef,
    BudgetUsage,
    ContradictionNote,
    Dossier,
    DossierExport,
    FailedOperation,
    Finding,
    IterationBudget,
    IterationDecision,
    Observation,
    Prediction,
    ProgressRecord,
    QuantitativeResult,
    Scope,
    now_iso,
)
from enzyme_x.workflow.semantics import (
    ClaimClass,
    DossierIntegrityError,
    OperationState,
    StopReason,
    WorkflowStage,
    WorkflowType,
    refusal_payload,
)
from enzyme_x.workforce.contracts import Citation, WorkerReport, WorkforceRun
from enzyme_x.workforce.semantics import ReportStatus

DOSSIER_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# record collection
# ---------------------------------------------------------------------------


@dataclass
class EvidenceBundle:
    """The session's own records, read once."""

    claims: list[CandidateClaim] = field(default_factory=list)
    experiments: list[Experiment] = field(default_factory=list)
    publications: dict[str, Publication] = field(default_factory=dict)

    def citation_for(self, publication_id: str | None) -> list[Citation]:
        if not publication_id:
            return []
        publication = self.publications.get(publication_id)
        if publication is None:
            return []
        source = publication.doi or publication.pmid or publication.pmcid or publication.id
        return [
            Citation(
                source=str(source),
                locator="abstract" if publication.abstract else "title",
                title=(publication.title or "")[:500] or None,
                evidence_id=publication.id,
            )
        ]

    @property
    def verified_claims(self) -> list[CandidateClaim]:
        return [claim for claim in self.claims if claim.status == "verified"]

    @property
    def contradictory_claims(self) -> list[CandidateClaim]:
        return [claim for claim in self.claims if claim.status == "contradictory"]


def collect_evidence(db: Session, session_id: str, *, limit: int = 1000) -> EvidenceBundle:
    """Read the session's claims, their applied experiments and cited publications."""

    repo = ResearchRepository(db)
    claims: list[CandidateClaim] = list(repo.claims_for(session_id, limit=limit))
    experiments: list[Experiment] = []
    publications: dict[str, Publication] = {}
    for claim in claims:
        if claim.applied_experiment_id:
            experiment = db.get(Experiment, claim.applied_experiment_id)
            if experiment is not None:
                experiments.append(experiment)
        if claim.publication_id and claim.publication_id not in publications:
            publication = db.get(Publication, claim.publication_id)
            if publication is not None:
                publications[claim.publication_id] = publication
    return EvidenceBundle(claims=claims, experiments=experiments, publications=publications)


# ---------------------------------------------------------------------------
# worker report mapping
# ---------------------------------------------------------------------------


def _report(record: WorkforceRun | None, task_id: str) -> WorkerReport | None:
    if record is None:
        return None
    return record.report(task_id)


def _as_claim_class(value: str | None, default: ClaimClass = ClaimClass.LITERATURE) -> ClaimClass:
    try:
        return ClaimClass(str(value))
    except ValueError:
        return default


def findings_from_reports(record: WorkforceRun | None) -> list[Finding]:
    """Map worker payloads into findings, keeping each report's own support."""

    findings: list[Finding] = []
    if record is None:
        return findings
    for report in record.reports:
        payload = report.payload or {}
        role = report.role.value
        if role == "literature_scientist":
            for claim in payload.get("claims") or []:
                citations = [Citation.model_validate(item) for item in claim.get("citations") or []]
                evidence = [c.evidence_id for c in citations if c.evidence_id]
                limitations = list(claim.get("limitations") or [])
                if not evidence and not citations:
                    continue
                findings.append(
                    Finding(
                        statement=str(claim.get("statement") or "")[:1500],
                        claim_class=ClaimClass.LITERATURE,
                        citations=citations,
                        evidence_ids=evidence,
                        confidence=min(report.confidence, 0.6),
                        confidence_basis="literature_snippet",
                        source_task=report.task_id,
                        limitations=limitations + ["snippet-level reading, not full text"],
                    )
                )
        elif role == "evidence_curator":
            for measurement in payload.get("measurements") or []:
                if not measurement.get("verified"):
                    continue
                evidence = [str(item) for item in measurement.get("evidence_ids") or []]
                details = [
                    str(measurement.get("statement") or ""),
                    str(measurement.get("value")) if measurement.get("value") is not None else "",
                    str(measurement.get("unit") or ""),
                ]
                statement = " ".join(part for part in details if part).strip()
                if not statement:
                    continue
                findings.append(
                    Finding(
                        statement=statement[:1500],
                        claim_class=ClaimClass.LITERATURE,
                        evidence_ids=evidence,
                        confidence=min(report.confidence, 0.6),
                        confidence_basis="curator_review",
                        source_task=report.task_id,
                        limitations=list(measurement.get("notes") or []),
                    )
                )
        elif role == "protein_scientist":
            accession = payload.get("accession") or payload.get("protein_id") or "protein"
            statement = (
                f"{accession}: sequence length {payload.get('sequence_length')}, "
                f"{payload.get('structure_count', 0)} structure(s), "
                f"{payload.get('experiment_count', 0)} recorded experiment(s)"
            )
            evidence = [str(payload.get("protein_id"))] if payload.get("protein_id") else []
            if evidence:
                findings.append(
                    Finding(
                        statement=statement,
                        claim_class=ClaimClass.DATABASE,
                        evidence_ids=evidence,
                        confidence=0.7,
                        confidence_basis="record_counts",
                        source_task=report.task_id,
                        limitations=list(payload.get("notes") or []),
                    )
                )
        elif role == "dataset_scientist":
            verdict = payload.get("eligibility_verdict") or "not assessed"
            rows = payload.get("row_count")
            statement = (
                f"dataset {payload.get('dataset_id') or 'unspecified'}: "
                f"{rows if rows is not None else 'unknown'} row(s), verdict {verdict}, "
                f"{len(payload.get('leakage_findings') or [])} leakage finding(s)"
            )
            evidence = [str(payload.get("dataset_id"))] if payload.get("dataset_id") else []
            if evidence:
                findings.append(
                    Finding(
                        statement=statement,
                        claim_class=ClaimClass.DATABASE,
                        evidence_ids=evidence,
                        confidence=0.6,
                        confidence_basis="dataset_audit",
                        source_task=report.task_id,
                        limitations=list(payload.get("exclusions") or []),
                    )
                )
        elif role == "reproducibility_auditor":
            for item in payload.get("findings") or []:
                message = str(item.get("message") or "").strip()
                if not message:
                    continue
                findings.append(
                    Finding(
                        statement=f"audit [{item.get('code')}]: {message}"[:1500],
                        claim_class=ClaimClass.COMPUTATIONAL,
                        evidence_ids=[str(x) for x in item.get("evidence_ids") or []],
                        confidence=0.5,
                        confidence_basis="independent_critique",
                        source_task=report.task_id,
                        limitations=["an audit finding, not a scientific result"],
                    )
                )
    return findings


def quantitative_from_reports(
    record: WorkforceRun | None,
) -> tuple[list[QuantitativeResult], list[FailedOperation]]:
    """Metrics the tools actually returned, with denominators; everything else discarded."""

    results: list[QuantitativeResult] = []
    rejected: list[FailedOperation] = []
    if record is None:
        return results, rejected
    ml = _report(record, "t5-ml")
    if ml is not None:
        payload = ml.payload or {}
        metrics = dict(payload.get("metrics") or {})
        seeds = [int(seed) for seed in payload.get("seeds") or []]
        run_ids = [str(item) for item in payload.get("run_ids") or []]
        if metrics and (not run_ids or not seeds):
            rejected.append(
                FailedOperation(
                    stage=WorkflowStage.VALIDATION,
                    operation="ml metrics",
                    state=OperationState.REFUSED,
                    reason=(
                        "a training report carried metrics without run ids or a seed list; the "
                        "numbers were discarded rather than published untraceable"
                    ),
                    tool="ml.training_execute",
                    run_id=record.run_id,
                )
            )
        elif metrics:
            for metric, value in metrics.items():
                results.append(
                    QuantitativeResult(
                        metric=str(metric),
                        value=float(value),
                        denominator=len(seeds) or 1,
                        denominator_unit="seeds",
                        uncertainty=None,
                        uncertainty_absent_reason=(
                            "the training tool returned one value per seed without a spread; no "
                            "uncertainty was computed"
                        ),
                        basis="measured",
                        run_ids=run_ids,
                        tool="ml.training_execute",
                        source_ids=[ml.task_id],
                    )
                )
        elif payload.get("approval_state") == "approval_required":
            rejected.append(
                FailedOperation(
                    stage=WorkflowStage.EXECUTION,
                    operation="ml training",
                    state=OperationState.BLOCKED,
                    reason="training needs a named human approval; nothing was trained",
                    tool="ml.training_execute",
                    run_id=record.run_id,
                )
            )
    hpc = _report(record, "t6-hpc")
    if hpc is not None:
        payload = hpc.payload or {}
        for estimate in payload.get("estimates") or []:
            walltime = estimate.get("walltime_minutes")
            items = estimate.get("items")
            if not isinstance(walltime, (int, float)):
                continue
            results.append(
                QuantitativeResult(
                    metric=f"{estimate.get('workload')}_walltime_minutes",
                    value=float(walltime),
                    unit="min",
                    denominator=int(items) if isinstance(items, int) and items > 0 else 1,
                    denominator_unit="items",
                    basis="estimated",
                    note=str(
                        estimate.get("basis") or "heuristic estimate from declared parameters"
                    ),
                    tool="hpc.estimate_resources",
                    source_ids=[hpc.task_id],
                )
            )
        for job in payload.get("refused_jobs") or []:
            rejected.append(
                FailedOperation(
                    stage=WorkflowStage.EXECUTION,
                    operation=f"submit {job.get('workload')}",
                    state=OperationState.BLOCKED,
                    reason=str(job.get("reason") or "not submitted"),
                    tool="hpc.submit_job",
                    run_id=record.run_id,
                )
            )
    return results, rejected


def observations_from_bundle(bundle: EvidenceBundle) -> list[Observation]:
    """Experimental measurements that exist in the project's records."""

    observations: list[Observation] = []
    for experiment in bundle.experiments:
        source_ids = [experiment.id]
        claim_id = (experiment.source_location or {}).get("candidate_claim_id")
        if claim_id:
            source_ids.append(str(claim_id))
        observations.append(
            Observation(
                statement=(
                    f"{experiment.endpoint} = {experiment.value} {experiment.unit or ''}".strip()
                    + (f" for {experiment.protein_id}" if experiment.protein_id else "")
                ),
                endpoint=experiment.endpoint,
                value=float(experiment.value) if experiment.value is not None else None,
                unit=experiment.unit,
                conditions=dict(experiment.conditions or {}),
                source_ids=source_ids,
                experiment_id=experiment.id,
                reviewed_by=(experiment.conditions or {}).get("reviewed_by"),
            )
        )
    return observations


def computational_outputs(
    db: Session, target_key: str | None
) -> tuple[list[Prediction], dict[str, str], list[ArtifactRef], list[str]]:
    """Model outputs recorded for a target: predictions, model versions, artifacts, caveats.

    A run trained on synthetic fixture data is still reported — hiding it would be worse —
    but it is labelled, and the label travels with the dossier limitation list.
    """

    from enzyme_x.database.prediction_models import TrainingRun

    predictions: list[Prediction] = []
    models: dict[str, str] = {}
    artifacts: list[ArtifactRef] = []
    limitations: list[str] = []
    if not target_key:
        return predictions, models, artifacts, limitations
    runs = (
        db.query(TrainingRun)
        .filter(TrainingRun.target_key == target_key)
        .filter(TrainingRun.status == "completed")
        .order_by(TrainingRun.created_at.desc())
        .limit(5)
        .all()
    )
    for run in runs:
        metrics = dict(run.metrics or {})
        uncertainty = dict(run.uncertainty_summary or {})
        rmse = metrics.get("rmse")
        models.setdefault(run.model_key, run.id)
        if isinstance(rmse, (int, float)):
            half_width = uncertainty.get("half_width") or uncertainty.get("conformal_half_width")
            predictions.append(
                Prediction(
                    statement=(
                        f"{run.model_key} predicts {run.target_key} with rmse {float(rmse):g} "
                        f"on a {run.split_strategy} split (seed {run.seed})"
                    ),
                    model_id=run.model_key,
                    run_id=run.id,
                    value=float(rmse),
                    unit="rmse",
                    uncertainty=float(half_width) if isinstance(half_width, (int, float)) else None,
                    domain_note=(
                        "validation domain is the recorded held-out split only; "
                        "no extrapolation is claimed"
                    ),
                )
            )
        if run.artifact_path:
            artifacts.append(
                ArtifactRef(
                    kind="model",
                    name=Path(run.artifact_path).name,
                    path=run.artifact_path,
                    sha256=run.artifact_checksum,
                    produced_by=run.model_key,
                    run_id=run.id,
                    checksum_absent_reason=(
                        None
                        if run.artifact_checksum
                        else "the training record carries no artifact checksum"
                    ),
                )
            )
        if run.is_synthetic:
            limitations.append(
                f"training run {run.id} used synthetic fixture data; its metric is a fixture, "
                "not a scientific measurement"
            )
    return predictions, models, artifacts, limitations


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------


def contradictions_from_bundle(
    bundle: EvidenceBundle, record: WorkforceRun | None
) -> list[ContradictionNote]:
    notes: list[ContradictionNote] = []
    for claim in bundle.contradictory_claims:
        recorded = (claim.verification or {}).get("contradictions") or []
        positions: list[str] = []
        evidence: list[str] = [claim.id]
        for item in recorded:
            if isinstance(item, dict):
                other = item.get("claim_id") or item.get("experiment_id")
                detail = item.get("value") or item.get("detail") or item.get("reason")
                positions.append(f"{other or 'other record'}: {detail or 'conflicting value'}")
                if other:
                    evidence.append(str(other))
            elif isinstance(item, str):
                positions.append(item)
        if len(positions) < 2:
            continue
        notes.append(
            ContradictionNote(
                subject=str(claim.endpoint or claim.claim_type or "claim"),
                positions=positions[:6],
                resolution=None,
                evidence_ids=evidence,
            )
        )
    if record is not None and record.synthesis is not None:
        for resolution in record.synthesis.resolutions:
            if resolution.verdict.value != "unresolved":
                continue
            # A resolution records which tasks it inspected, not their statements: only the
            # disagreement it can name is listed, never a paraphrase of one.
            positions = [
                f"{task} reported a different value for {resolution.fact_key}"
                for task in resolution.inspected_tasks[:4]
            ]
            if len(positions) < 2:
                continue
            notes.append(
                ContradictionNote(
                    subject=resolution.fact_key,
                    positions=positions,
                    resolution=resolution.reason or None,
                    evidence_ids=list(resolution.evidence_checked),
                )
            )
    return notes


def failed_operations(
    record: WorkforceRun | None,
    *,
    stage_failures: Iterable[FailedOperation] = (),
) -> list[FailedOperation]:
    operations = list(stage_failures)
    if record is not None:
        for report in record.reports:
            if report.status is ReportStatus.OK:
                continue
            operations.append(
                FailedOperation(
                    stage=_stage_for_role(report.role.value),
                    operation=f"{report.role.value}: {report.task_id}",
                    state=(
                        OperationState.UNAVAILABLE
                        if report.status is ReportStatus.UNAVAILABLE
                        else OperationState.FAILED
                        if report.status is ReportStatus.FAILED
                        else OperationState.REFUSED
                    ),
                    reason="; ".join(report.limitations) or f"report status {report.status.value}",
                    run_id=record.run_id,
                )
            )
    return operations


def _stage_for_role(role: str) -> WorkflowStage:
    mapping = {
        "literature_scientist": WorkflowStage.DISCOVERY,
        "evidence_curator": WorkflowStage.VERIFICATION,
        "protein_scientist": WorkflowStage.PROTEIN_DOSSIER,
        "dataset_scientist": WorkflowStage.DATASET_MODEL_AUDIT,
        "ml_scientist": WorkflowStage.EXECUTION,
        "hpc_scientist": WorkflowStage.EXECUTION,
        "reproducibility_auditor": WorkflowStage.CRITIQUE,
    }
    return mapping.get(role, WorkflowStage.EXECUTION)


def approvals_from(
    requested: Sequence[ApprovalRequest], record: WorkforceRun | None
) -> list[ApprovalRequest]:
    approvals: list[ApprovalRequest] = []
    seen: set[tuple[str, str]] = set()
    for item in requested:
        if (item.kind.value, item.target) in seen:
            continue
        seen.add((item.kind.value, item.target))
        approvals.append(item)
    if record is not None:
        for raw in record.approvals:
            kind = str(raw.get("kind") or "run")
            target = str(raw.get("target") or record.run_id)
            if (kind, target) in seen:
                continue
            seen.add((kind, target))
            approvals.append(
                ApprovalRequest(
                    kind=kind,  # type: ignore[arg-type]
                    target=target,
                    required_for=f"workforce run {record.run_id}",
                    granted=True,
                    approved_by=str(raw.get("approved_by") or "") or None,
                    note=str(raw.get("note") or ""),
                    recorded_at=raw.get("at"),
                )
            )
    return approvals


def build_dossier(
    *,
    bundle: EvidenceBundle,
    scope: Scope,
    workflow: WorkflowType,
    session_id: str,
    iteration: int,
    stage_status: Mapping[str, str],
    scorecard: Mapping[str, Any],
    progress: ProgressRecord,
    decision: IterationDecision,
    budget: IterationBudget,
    usage: BudgetUsage,
    started_at: str | None = None,
    generated_at: str | None = None,
    open_questions: Sequence[str] = (),
    status: str = "completed",
    stop_reason: StopReason | None = None,
    workforce: WorkforceRun | None = None,
    approvals: Sequence[ApprovalRequest] = (),
    validation_results: Sequence[QuantitativeResult] = (),
    artifacts: Sequence[ArtifactRef] = (),
    stage_failures: Sequence[FailedOperation] = (),
    limitations: Sequence[str] = (),
    predictions: Sequence[Prediction] = (),
    models: Mapping[str, str] | None = None,
    extra_findings: Sequence[Finding] = (),
    publish: bool = True,
    dossier_id: str | None = None,
) -> Dossier:
    """Assemble the dossier from records, reports and the stage ledger."""

    from enzyme_x.model_zoo.provenance import software_versions

    findings = findings_from_reports(workforce) if publish else []
    findings.extend(extra_findings if publish else [])

    claim_findings: list[Finding] = []
    for claim in bundle.verified_claims if publish else []:
        statement = (claim.extracted_text or "").strip()
        if not statement:
            statement = (
                f"{claim.endpoint or claim.claim_type}: "
                f"{claim.value if claim.value is not None else claim.value_text or 'reported'}"
                f" {claim.unit or ''}".strip()
            )
        claim_citations = bundle.citation_for(claim.publication_id)
        if not claim_citations and not claim.publication_id:
            continue
        claim_findings.append(
            Finding(
                statement=statement[:1500],
                claim_class=ClaimClass.LITERATURE,
                evidence_ids=[claim.id],
                citations=claim_citations,
                confidence=float(claim.confidence or 0.5),
                confidence_basis="deterministic_verification",
                limitations=list((claim.verification or {}).get("limitations") or []),
            )
        )
    findings.extend(claim_findings)

    metric_results, rejected = quantitative_from_reports(workforce)
    # The validation stage re-reads the same metrics with their uncertainty; keep that copy
    # and drop the report-level duplicate instead of publishing the same number twice.
    validated = [
        item
        for item in metric_results
        if not any(
            item.metric == confirmed.metric and set(item.run_ids) & set(confirmed.run_ids)
            for confirmed in validation_results
        )
    ]
    metric_results = [*validated, *validation_results]
    operations = failed_operations(workforce, stage_failures=[*stage_failures, *rejected])

    observations = observations_from_bundle(bundle)
    prediction_list = list(predictions) if publish else []
    if not publish:
        metric_results = []
        rejected = []

    contradictions = contradictions_from_bundle(bundle, workforce)
    outstanding = list(open_questions)
    outstanding.extend(scope_questions_open(scope))
    if workforce is not None and workforce.synthesis is not None:
        outstanding.extend(workforce.synthesis.open_questions)

    recommendations: list[str] = []
    if workforce is not None and workforce.synthesis is not None:
        recommendations.extend(workforce.synthesis.recommended_actions)
        limitations = [*limitations, *workforce.synthesis.limitations]
    if decision.next_task:
        recommendations.append(f"next iteration question: {decision.next_task}")

    evidence_ids: list[str] = []
    for finding in findings:
        evidence_ids.extend(finding.evidence_ids)
    for claim in bundle.claims:
        evidence_ids.append(claim.id)
    if workforce is not None:
        evidence_ids.extend(workforce.evidence_ids)
    citation_index: dict[str, Citation] = {}
    for finding in findings:
        for citation in finding.citations:
            citation_index.setdefault(f"{citation.source}|{citation.locator}", citation)

    tool_execution_ids: list[str] = []
    if workforce is not None:
        for report in workforce.reports:
            tool_execution_ids.extend(report.tool_execution_ids)

    run_ids: list[str] = []
    if workforce is not None:
        run_ids.append(workforce.run_id)
    for result in metric_results:
        run_ids.extend(result.run_ids)
        if result.source_ids:
            run_ids.extend(result.source_ids)
    for artifact in artifacts:
        if artifact.run_id:
            run_ids.append(artifact.run_id)

    model_versions = dict(models or {})
    for prediction in prediction_list:
        model_versions.setdefault(prediction.model_id, prediction.run_id or "unversioned")

    software = {
        **dict(software_versions()),
        "enzyme_x": _package_version("enzyme-x"),
        "dossier_schema": DOSSIER_VERSION,
    }

    stripped = [item for item in limitations if item]
    operational = [
        item
        for item in (list(workforce.operational_notes) if workforce is not None else [])
        if item
    ]

    dossier = Dossier(
        dossier_id=dossier_id or f"dossier-{session_id[:8]}-{iteration:02d}",
        session_id=session_id,
        iteration=iteration,
        workflow=workflow,
        objective=scope.objective,
        scope=scope,
        status=status,
        stop_reason=stop_reason,
        started_at=started_at,
        generated_at=generated_at or now_iso(),
        software=software,
        models=model_versions,
        findings=_dedupe_findings(findings),
        observations=observations,
        predictions=prediction_list,
        quantitative_results=metric_results,
        artifacts=list(artifacts),
        failed_operations=_dedupe_operations(operations),
        contradictions=contradictions,
        limitations=list(dict.fromkeys(stripped)),
        operational_notes=list(dict.fromkeys(operational)),
        outstanding_questions=list(dict.fromkeys(item for item in outstanding if item)),
        recommended_next_experiments=list(dict.fromkeys(item for item in recommendations if item)),
        approvals=approvals_from(approvals, workforce),
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        citations=list(citation_index.values()),
        tool_execution_ids=list(dict.fromkeys(tool_execution_ids)),
        run_ids=list(dict.fromkeys(run_ids)),
        stage_status=dict(stage_status),
        progress=progress.model_dump(mode="json"),
        scorecard=dict(scorecard),
    )
    return dossier.seal()


def scope_questions_open(scope: Scope) -> list[str]:
    return [
        question.question
        for question in scope.falsifiable_questions
        if question.status in {"open", "unresolved", "unanswerable"}
    ]


def _dedupe_findings(findings: Sequence[Finding]) -> list[Finding]:
    seen: set[str] = set()
    out: list[Finding] = []
    for finding in findings:
        key = finding.statement.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(finding)
    return out


def _dedupe_operations(operations: Sequence[FailedOperation]) -> list[FailedOperation]:
    seen: set[tuple[str, str]] = set()
    out: list[FailedOperation] = []
    for operation in operations:
        key = (operation.operation, operation.reason)
        if key in seen:
            continue
        seen.add(key)
        out.append(operation)
    return out


def _package_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - editable installs
        return None


# ---------------------------------------------------------------------------
# rendering and export
# ---------------------------------------------------------------------------


def render_markdown(dossier: Dossier) -> str:
    """A deterministic Markdown rendering of the same object."""

    lines: list[str] = []
    add = lines.append
    add(f"# Research dossier — {dossier.objective}")
    add("")
    add(f"- dossier: `{dossier.dossier_id}` (schema {dossier.schema_version})")
    add(f"- session: `{dossier.session_id}` · iteration {dossier.iteration}")
    add(f"- workflow: `{dossier.workflow.value}`")
    add(
        f"- status: {dossier.status}"
        + (f" · stop: {dossier.stop_reason.value}" if dossier.stop_reason else "")
    )
    add(f"- generated: {dossier.generated_at}")
    add(f"- checksum: `{dossier.checksum}`")
    add("")

    add("## 1. Objective and scope")
    add("")
    add(dossier.scope.objective)
    add("")
    if dossier.scope.in_scope:
        add("In scope:")
        for item in dossier.scope.in_scope:
            add(f"- {item}")
        add("")
    if dossier.scope.out_of_scope:
        add("Out of scope:")
        for item in dossier.scope.out_of_scope:
            add(f"- {item}")
        add("")
    add("Success criteria:")
    for criterion in dossier.scope.success_criteria:
        state = (
            "met"
            if criterion.satisfied is True
            else "not met"
            if criterion.satisfied is False
            else "not evaluated"
        )
        add(f"- [{state}] {criterion.statement} (measured by {criterion.measurable_by})")
    add("")
    add("Falsifiable questions:")
    for question in dossier.scope.falsifiable_questions:
        add(f"- ({question.status}) {question.question} — falsified if: {question.falsified_if}")
    add("")

    add("## 2. Dates and versions")
    add("")
    add(f"- started: {dossier.started_at or 'not recorded'}")
    add(f"- generated: {dossier.generated_at}")
    for key, value in sorted(dossier.software.items()):
        add(f"- {key}: {value if value is not None else 'not installed'}")
    for key, value in sorted(dossier.models.items()):
        add(f"- model `{key}`: {value}")
    add("")

    add("## 3. Evidence-backed findings")
    add("")
    if not dossier.findings:
        add("_No finding cleared the evidence bar in this iteration._")
    for finding in dossier.findings:
        support = ", ".join(finding.evidence_ids) or ", ".join(
            citation.source for citation in finding.citations
        )
        add(f"- [{finding.claim_class.value}] {finding.statement}")
        confidence = f"{finding.confidence:.2f} ({finding.confidence_basis})"
        add(f"  - support: {support or 'none recorded'} · confidence {confidence}")
        if finding.limitations:
            add(f"  - limits: {'; '.join(finding.limitations)}")
    add("")

    add("## 4. Experimental observations (measured, not predicted)")
    add("")
    if not dossier.observations:
        add("_No experimental observation is recorded for this session._")
    for observation in dossier.observations:
        add(
            f"- {observation.statement}"
            + (f" · conditions {observation.conditions}" if observation.conditions else "")
            + f" · sources {', '.join(observation.source_ids) or 'none'}"
        )
    add("")

    add("## 5. Computational predictions (model output, not measurement)")
    add("")
    if not dossier.predictions:
        add("_No model prediction is recorded for this session._")
    for prediction in dossier.predictions:
        add(f"- {prediction.statement}")
        add(
            f"  - model `{prediction.model_id}`"
            + (f" · run `{prediction.run_id}`" if prediction.run_id else "")
            + (
                f" · uncertainty {prediction.uncertainty}"
                if prediction.uncertainty is not None
                else ""
            )
            + (f" · {prediction.domain_note}" if prediction.domain_note else "")
        )
    add("")

    add("## 6. Quantitative results")
    add("")
    if not dossier.quantitative_results:
        add("_No quantitative result is available; nothing was measured in this iteration._")
    for result in dossier.quantitative_results:
        uncertainty = (
            f"{result.uncertainty} ({result.uncertainty_kind})"
            if result.uncertainty is not None
            else f"none — {result.uncertainty_absent_reason}"
        )
        add(
            f"- {result.metric} = {result.value:g} {result.unit or ''}".rstrip()
            + f" · over {result.denominator} {result.denominator_unit}"
            + f" · uncertainty {uncertainty}"
            + f" · basis {result.basis}"
        )
        if result.run_ids:
            add(f"  - runs: {', '.join(result.run_ids)}")
    add("")

    add("## 7. Tool/run ids and artifact checksums")
    add("")
    add(f"- workforce/tool runs: {', '.join(dossier.run_ids) or 'none'}")
    add(f"- tool executions: {', '.join(dossier.tool_execution_ids) or 'none'}")
    if not dossier.artifacts:
        add("- artifacts: none produced")
    for artifact in dossier.artifacts:
        add(
            f"- artifact `{artifact.name}` ({artifact.kind})"
            + (
                f" sha256 `{artifact.sha256}`"
                if artifact.sha256
                else f" — {artifact.checksum_absent_reason}"
            )
        )
    add("")

    add("## 8. Failed, blocked or unavailable operations")
    add("")
    if not dossier.failed_operations:
        add("_None._")
    for operation in dossier.failed_operations:
        add(
            f"- [{operation.state.value}] {operation.stage.value}: {operation.operation} — "
            f"{operation.reason}"
        )
    add("")

    add("## 9. Contradictions and limitations")
    add("")
    if not dossier.contradictions:
        add("_No contradiction was recorded._")
    for contradiction in dossier.contradictions:
        add(f"- **{contradiction.subject}**")
        for position in contradiction.positions:
            add(f"  - {position}")
        add(f"  - resolution: {contradiction.resolution or 'unresolved — kept visible'}")
    add("")
    if dossier.limitations:
        add("Limitations:")
        for item in dossier.limitations:
            add(f"- {item}")
        add("")
    if dossier.operational_notes:
        add("Operational notes (run bookkeeping, not a statement about the evidence):")
        for item in dossier.operational_notes:
            add(f"- {item}")
        add("")

    add("## 10. Outstanding questions")
    add("")
    if not dossier.outstanding_questions:
        add("_None recorded._")
    for item in dossier.outstanding_questions:
        add(f"- {item}")
    add("")

    add("## 11. Recommended next experiments")
    add("")
    if not dossier.recommended_next_experiments:
        add("_None recommended by this iteration._")
    for item in dossier.recommended_next_experiments:
        add(f"- {item}")
    add("")

    add("## 12. Approvals required")
    add("")
    if not dossier.approvals:
        add("_No approval was required by this workflow._")
    for approval in dossier.approvals:
        state = (
            f"granted by {approval.approved_by or 'unnamed'}" if approval.granted else "not granted"
        )
        add(f"- {approval.kind} for {approval.target}: {state} ({approval.required_for})")
    add("")
    add("---")
    add(
        "_Generated by Enzyme-X from persisted records. Every figure above cites the record it "
        "came from; nothing in this dossier is estimated unless it says so._"
    )
    return "\n".join(lines) + "\n"


def export_dossier(dossier: Dossier, root: Path, *, allow_overwrite: bool = False) -> DossierExport:
    """Write the JSON dossier and its Markdown rendering; refuse to rewrite a different one."""

    if not dossier.verify():
        raise DossierIntegrityError(
            f"dossier {dossier.dossier_id} does not match its checksum; refusing to export"
        )
    target = Path(root) / dossier.session_id
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / f"iteration-{dossier.iteration:02d}.json"
    markdown_path = target / f"iteration-{dossier.iteration:02d}.md"
    body = json.dumps(dossier.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    if json_path.exists() and not allow_overwrite:
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        if existing.get("checksum") != dossier.checksum:
            raise DossierIntegrityError(
                f"{json_path} already holds a different dossier (checksum mismatch); "
                "a published dossier is not silently rewritten"
            )
    json_path.write_text(body, encoding="utf-8")
    markdown_path.write_text(render_markdown(dossier), encoding="utf-8")
    return DossierExport(
        dossier_id=dossier.dossier_id,
        json_path=str(json_path),
        markdown_path=str(markdown_path),
        checksum=dossier.checksum,
        bytes=len(body.encode("utf-8")),
    )


def load_dossier(path: Path) -> Dossier:
    """Read a dossier back and verify its checksum."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    dossier = Dossier.model_validate(payload)
    if not dossier.verify():
        raise DossierIntegrityError(f"{path} does not match its recorded checksum")
    return dossier


def dossier_files(root: Path, session_id: str) -> list[dict[str, Any]]:
    """Every dossier written for a session, newest iteration last."""

    folder = Path(root) / session_id
    if not folder.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(folder.glob("iteration-*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # pragma: no cover - corrupt file
            items.append({"path": str(path), "error": str(exc)})
            continue
        items.append(
            {
                "path": str(path),
                "iteration": payload.get("iteration"),
                "dossier_id": payload.get("dossier_id"),
                "checksum": payload.get("checksum"),
                "stop_reason": payload.get("stop_reason"),
                "findings": len(payload.get("findings") or []),
                "quantitative_results": len(payload.get("quantitative_results") or []),
            }
        )
    return items


def refusal(exc: Exception) -> dict[str, Any]:
    """Normalise an exception into a dossier-safe refusal record."""

    if isinstance(exc, EnzymeXError) and hasattr(exc, "reason"):
        return refusal_payload(exc)  # type: ignore[arg-type]
    return {"reason": "error", "error": type(exc).__name__, "message": str(exc)}
