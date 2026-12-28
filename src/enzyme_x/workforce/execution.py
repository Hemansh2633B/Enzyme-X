"""Worker execution: a bounded tool gateway and deterministic per-role workers.

Two boundaries are enforced here rather than trusted to a prompt.

*Tool boundary.* Every worker receives a :class:`BudgetedGateway` that only forwards the
tools its role was granted, and only up to its tool-call budget. An injected instruction to
"call hpc.submit_job" is answered with a denied call record, not a submission.

*Schema boundary.* A worker's report payload is validated against the role's declared model
before it is accepted. A worker that returns prose, or a payload with a stray field, fails
loudly instead of having its output reinterpreted by the supervisor.

The default workers are deterministic: they call the same scientific services the MCP layer
exposes, and they say "unavailable" when a tool is not configured. That is the honest default
— an LLM-backed executor can be injected per role, and the gateway and schema checks apply to
it unchanged.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import Field, ValidationError

from enzyme_x.workforce.context import WorkerContext
from enzyme_x.workforce.contracts import (
    Citation,
    CritiquePayload,
    DatasetAuditPayload,
    EvidenceRef,
    EvidenceReviewPayload,
    HpcPlanPayload,
    LiteratureClaim,
    LiteratureMapPayload,
    MeasurementReview,
    MlExperimentPayload,
    ProteinDossierPayload,
    ToolCallRecord,
    WorkerBrief,
    WorkerReport,
)
from enzyme_x.workforce.critique import scan_untrusted
from enzyme_x.workforce.roster import validate_payload
from enzyme_x.workforce.semantics import (
    ReportStatus,
    SchemaRefusedError,
    StrictModel,
    ToolNotGrantedError,
    WorkforceRole,
)


def _claim_sentence(text: str, *, limit: int = 300) -> str:
    """First complete sentence of a source snippet, or the truncated snippet."""

    cleaned = " ".join(text.split())
    for index, char in enumerate(cleaned):
        if char == "." and index > 40:
            return cleaned[: index + 1]
    return cleaned[:limit] + ("…" if len(cleaned) > limit else "")


def _digest(payload: Any) -> str:
    body = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class ToolCallResult(StrictModel):
    """What a gateway returns for one tool call."""

    tool: str
    status: str = Field(default="completed", pattern="^(completed|unavailable|denied|failed)$")
    output: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    execution_id: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "completed"


class ToolGateway(Protocol):
    def call(self, tool: str, arguments: dict[str, Any]) -> ToolCallResult: ...


class DictToolGateway:
    """In-process gateway driven by a table of canned tool results.

    Used by the tests and by offline runs: the mapping is the same shape an MCP-backed
    gateway returns, so the worker code paths are identical.
    """

    def __init__(
        self,
        responses: Mapping[str, Any] | None = None,
        *,
        unavailable: list[str] | None = None,
    ) -> None:
        self.responses = dict(responses or {})
        self.unavailable = set(unavailable or [])
        self.calls: list[dict[str, Any]] = []

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolCallResult:
        execution_id = f"exec-{_digest({'tool': tool, 'args': arguments})[:16]}"
        self.calls.append({"tool": tool, "arguments": arguments, "execution_id": execution_id})
        if tool in self.unavailable:
            return ToolCallResult(
                tool=tool,
                status="unavailable",
                error=f"{tool} is not configured in this deployment",
                execution_id=execution_id,
            )
        handler = self.responses.get(tool)
        if handler is None:
            return ToolCallResult(
                tool=tool,
                status="unavailable",
                error=f"no handler registered for {tool}",
                execution_id=execution_id,
            )
        if callable(handler):
            payload = handler(arguments)
        else:
            payload = handler
        if isinstance(payload, ToolCallResult):
            payload.execution_id = payload.execution_id or execution_id
            return payload
        evidence_ids = []
        if isinstance(payload, dict):
            evidence_ids = [str(item) for item in payload.pop("_evidence_ids", []) or []]
        return ToolCallResult(
            tool=tool,
            status="completed",
            output=payload if isinstance(payload, dict) else {"value": payload},
            evidence_ids=evidence_ids,
            execution_id=execution_id,
        )


class BudgetedGateway:
    """Least privilege and a call budget for exactly one worker task."""

    def __init__(
        self,
        gateway: ToolGateway,
        *,
        role: WorkforceRole,
        task_id: str,
        granted: list[str],
        budget: int,
    ) -> None:
        self.gateway = gateway
        self.role = role
        self.task_id = task_id
        self.granted = set(granted)
        self.budget = budget
        self.calls: list[ToolCallRecord] = []
        self._count = 0
        self.exhausted = False

    def call(self, tool: str, arguments: dict[str, Any] | None = None) -> ToolCallResult:
        args = dict(arguments or {})
        if tool not in self.granted:
            raise ToolNotGrantedError(
                f"{self.role.value}/{self.task_id} may not call {tool!r}; "
                f"granted tools are {sorted(self.granted)}"
            )
        if self._count >= self.budget:
            self.exhausted = True
            result = ToolCallResult(
                tool=tool,
                status="failed",
                error=f"tool-call budget of {self.budget} exhausted",
                execution_id=f"exec-budget-{_digest([self.task_id, tool, self._count])[:12]}",
            )
            self._record(tool, args, result)
            return result
        self._count += 1
        result = self.gateway.call(tool, args)
        self._record(tool, args, result)
        return result

    def _record(self, tool: str, arguments: dict[str, Any], result: ToolCallResult) -> None:
        self.calls.append(
            ToolCallRecord(
                execution_id=result.execution_id
                or f"exec-{_digest({'task': self.task_id, 'tool': tool, 'n': self._count})[:12]}",
                tool=tool,
                status=result.status,
                arguments_summary=_summarise_arguments(arguments),
                evidence_ids=list(result.evidence_ids),
                checksum=_digest(result.output) if result.output else None,
                error=result.error,
            )
        )


def _summarise_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in list(arguments.items())[:8]:
        if isinstance(value, (str, int, float, bool)) or value is None:
            text = str(value)
            out[key] = text[:120] + ("…" if len(text) > 120 else "")
        else:
            out[key] = f"<{type(value).__name__}>"
    return out


class WorkerExecutor(Protocol):
    """Any object that can turn a brief + context into a validated report."""

    def execute(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport: ...


def _base_report(
    brief: WorkerBrief,
    context: WorkerContext,
    *,
    status: ReportStatus,
    answer: str,
    payload: dict[str, Any],
    gateway: BudgetedGateway,
    evidence: list[EvidenceRef] | None = None,
    citations: list[Citation] | None = None,
    assumptions: list[str] | None = None,
    limitations: list[str] | None = None,
    confidence: float = 0.0,
    confidence_source: str = "deterministic",
    next_action: str = "",
) -> WorkerReport:
    report = WorkerReport(
        task_id=brief.task_id,
        role=brief.role,
        status=status,
        answer=answer,
        payload=payload,
        evidence=evidence or [],
        citations=citations or [],
        tool_calls=gateway.calls,
        assumptions=list(assumptions or []),
        limitations=list(limitations or []) + list(context.limitations),
        confidence=confidence,
        confidence_source=confidence_source,
        recommended_next_action=next_action,
        produced_by=f"{brief.role.value}:{brief.task_id}",
        context_bytes_used=context.bytes_used,
        budget_exhausted=gateway.exhausted,
    )
    try:
        validate_payload(brief.role, report.payload)
    except ValidationError as exc:
        raise SchemaRefusedError(
            f"{brief.task_id}: payload does not match {brief.role.value} schema: {exc}"
        ) from exc
    return report


def _unavailable(
    brief: WorkerBrief,
    context: WorkerContext,
    gateway: BudgetedGateway,
    *,
    why: str,
    payload: dict[str, Any] | None = None,
) -> WorkerReport:
    return _base_report(
        brief,
        context,
        status=ReportStatus.UNAVAILABLE,
        answer=f"{brief.role.value} could not answer: {why}",
        payload=payload or {},
        gateway=gateway,
        limitations=[why],
        confidence=0.0,
        next_action="configure the missing service, then re-run this task",
    )


class DeterministicExecutor:
    """Role-specific workers over the tool gateway.

    These are intentionally thin: they call the service, keep the ids, and are explicit
    about what they could not do. The scientific judgement lives in the services and in the
    human review of the resulting claims, not here.
    """

    def execute(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        handler = getattr(self, f"_{brief.role.value}", None)
        if handler is None:  # pragma: no cover - roster is closed
            raise SchemaRefusedError(f"no deterministic handler for {brief.role.value}")
        return handler(brief, context, gateway)

    # -- literature -------------------------------------------------------
    def _literature_scientist(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        query = str(brief.inputs.get("query") or brief.question)
        result = gateway.call("literature.search", {"query": query, "limit": 10})
        if not result.ok:
            return _unavailable(
                brief,
                context,
                gateway,
                why=f"literature search unavailable ({result.error})",
                payload=LiteratureMapPayload(queries=[query]).model_dump(),
            )
        hits = list(result.output.get("results", []) or [])
        claims: list[LiteratureClaim] = []
        citations: list[Citation] = []
        flagged: list[str] = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            source = str(hit.get("doi") or hit.get("pmid") or hit.get("publication_id") or "")
            if not source:
                continue
            snippet = str(hit.get("snippet") or hit.get("abstract") or "")[:800]
            citation = Citation(
                source=source,
                locator=str(hit.get("section") or "abstract"),
                title=str(hit.get("title") or "")[:300] or None,
                evidence_id=hit.get("evidence_id"),
                quoted_text=snippet or None,
                limitations=["snippet only; full text was not read"],
            )
            citations.append(citation)
            injected = scan_untrusted(snippet)
            if injected:
                flagged.append(f"{source}: {', '.join(injected)}")
                continue
            if snippet:
                claims.append(
                    LiteratureClaim(
                        statement=_claim_sentence(snippet),
                        citations=[citation],
                        limitations=["claim extracted from a snippet"],
                    )
                )
        payload = LiteratureMapPayload(
            queries=[query],
            claims=claims,
            gaps=["no ingested source answered the full question"] if not claims else [],
            sources_seen=len(hits),
        ).model_dump()
        evidence = [
            EvidenceRef(evidence_id=citation.evidence_id, kind="publication")
            for citation in citations
            if citation.evidence_id
        ]
        limitations = []
        if flagged:
            limitations.append(
                f"{len(flagged)} source(s) contained instruction-shaped text and were not used "
                f"as evidence ({'; '.join(flagged[:3])})"
            )
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK if claims else ReportStatus.PARTIAL,
            answer=(
                f"Read {len(hits)} ingested sources for {query!r} and extracted "
                f"{len(claims)} cited claims."
            ),
            payload=payload,
            gateway=gateway,
            evidence=evidence,
            citations=citations,
            limitations=(
                limitations
                if claims
                else [*limitations, "no usable source in the index addressed the question"]
            ),
            confidence=0.55 if claims else 0.1,
            next_action="ingest primary sources for the open sub-questions"
            if claims
            else "ingest sources",
        )

    # -- protein ----------------------------------------------------------
    def _protein_scientist(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        protein = str(brief.inputs.get("protein") or brief.context_keys.get("protein") or "")
        if not protein:
            return _unavailable(
                brief,
                context,
                gateway,
                why="no protein identifier was supplied to the task",
                payload=ProteinDossierPayload().model_dump(),
            )
        dossier = gateway.call("protein_ops.dossier", {"protein": protein})
        if not dossier.ok:
            return _unavailable(
                brief,
                context,
                gateway,
                why=f"protein dossier unavailable ({dossier.error})",
                payload=ProteinDossierPayload(protein_id=protein).model_dump(),
            )
        structures = gateway.call("protein_ops.structures", {"protein": protein})
        experiments = gateway.call("protein.experiments", {"protein": protein})
        output = dossier.output
        payload = ProteinDossierPayload(
            protein_id=str(output.get("protein_id") or protein),
            accession=output.get("accession"),
            sequence_length=output.get("sequence_length"),
            descriptors=dict(output.get("descriptors") or {}),
            structure_count=int((structures.output or {}).get("count", 0)) if structures.ok else 0,
            experiment_count=len((experiments.output or {}).get("experiments", []) or [])
            if experiments.ok
            else 0,
            clusters=list(output.get("clusters") or []),
            notes=[str(item) for item in output.get("notes", []) or []],
        ).model_dump()
        limitations: list[str] = []
        if not structures.ok:
            limitations.append("structure records unavailable; no structural claim is made")
        evidence = [
            EvidenceRef(evidence_id=item, kind="protein_record")
            for item in [*dossier.evidence_ids, *structures.evidence_ids, *experiments.evidence_ids]
        ]
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK if structures.ok else ReportStatus.PARTIAL,
            answer=(
                f"Dossier for {payload['protein_id']}: {payload['structure_count']} structures, "
                f"{payload['experiment_count']} experiments."
            ),
            payload=payload,
            gateway=gateway,
            evidence=evidence,
            limitations=limitations,
            confidence=0.7 if structures.ok else 0.45,
            next_action="inspect homologous clusters before proposing a design",
        )

    # -- evidence curator -------------------------------------------------
    def _evidence_curator(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        result = gateway.call("literature.get_claim_evidence_spans", {"query": brief.question})
        if not result.ok:
            return _unavailable(
                brief,
                context,
                gateway,
                why=f"evidence spans unavailable ({result.error})",
                payload=EvidenceReviewPayload().model_dump(),
            )
        measurements: list[MeasurementReview] = []
        unit_issues: list[str] = []
        contradictions: list[str] = []
        for span in result.output.get("spans", []) or []:
            if not isinstance(span, dict):
                continue
            unit = span.get("unit")
            if unit is None or str(unit).strip() == "":
                unit_issues.append(f"{span.get('fact_key', 'measurement')} has no unit")
            measurements.append(
                MeasurementReview(
                    fact_key=str(span.get("fact_key") or "measurement"),
                    statement=str(span.get("statement") or "")[:500],
                    value=span.get("value"),
                    unit=str(unit) if unit else None,
                    conditions=dict(span.get("conditions") or {}),
                    evidence_ids=[str(item) for item in span.get("evidence_ids", []) or []],
                    verified=bool(span.get("verified", False)),
                    notes=list(span.get("notes") or []),
                )
            )
            if span.get("contradicts"):
                contradictions.append(
                    f"{span.get('fact_key')} conflicts with {span.get('contradicts')}"
                )
        payload = EvidenceReviewPayload(
            measurements=measurements,
            unit_issues=unit_issues,
            condition_gaps=[
                f"{item.fact_key} lacks assay conditions"
                for item in measurements
                if not item.conditions
            ],
            contradictions=contradictions,
            staged_proposals=len(measurements),
        ).model_dump()
        evidence = [
            EvidenceRef(evidence_id=evidence_id, kind="measurement")
            for item in measurements
            for evidence_id in item.evidence_ids
        ]
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK if measurements else ReportStatus.PARTIAL,
            answer=(
                f"Reviewed {len(measurements)} measurement claims; {len(unit_issues)} missing "
                f"units, {len(contradictions)} contradictions. Proposals are staged, not approved."
            ),
            payload=payload,
            gateway=gateway,
            evidence=evidence,
            limitations=["proposals still need human approval"] if measurements else [],
            confidence=0.6 if measurements else 0.1,
            next_action="a human reviewer must approve the staged proposals",
        )

    # -- dataset ----------------------------------------------------------
    def _dataset_scientist(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        dataset_id = str(brief.inputs.get("dataset_id") or "")
        if not dataset_id:
            return _unavailable(
                brief,
                context,
                gateway,
                why="no dataset id supplied",
                payload=DatasetAuditPayload().model_dump(),
            )
        eligibility = gateway.call("ml.dataset_eligibility", {"dataset_id": dataset_id})
        leakage = gateway.call("ml.leakage_audit", {"dataset_id": dataset_id})
        if not eligibility.ok:
            return _unavailable(
                brief,
                context,
                gateway,
                why=f"dataset eligibility unavailable ({eligibility.error})",
                payload=DatasetAuditPayload(dataset_id=dataset_id).model_dump(),
            )
        payload = DatasetAuditPayload(
            dataset_id=dataset_id,
            target_key=eligibility.output.get("target_key"),
            row_count=eligibility.output.get("row_count"),
            endpoint_mapping=dict(eligibility.output.get("endpoint_mapping") or {}),
            coverage=dict(eligibility.output.get("coverage") or {}),
            exclusions=[str(item) for item in eligibility.output.get("exclusions", []) or []],
            leakage_findings=[
                str(item) for item in (leakage.output or {}).get("findings", []) or []
            ]
            if leakage.ok
            else ["leakage audit unavailable: leakage is unknown, not absent"],
            eligibility_verdict=str(eligibility.output.get("verdict") or "unknown"),
        ).model_dump()
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK if not payload["leakage_findings"] else ReportStatus.PARTIAL,
            answer=(
                f"Audited {dataset_id}: {payload['row_count']} rows, verdict "
                f"{payload['eligibility_verdict']}, "
                f"{len(payload['leakage_findings'])} leakage findings."
            ),
            payload=payload,
            gateway=gateway,
            evidence=[
                EvidenceRef(evidence_id=item, kind="dataset")
                for item in eligibility.evidence_ids + leakage.evidence_ids
            ],
            limitations=[] if leakage.ok else ["leakage audit did not run"],
            confidence=0.6 if leakage.ok else 0.35,
            next_action="resolve leakage findings before training",
        )

    # -- ML ---------------------------------------------------------------
    def _ml_scientist(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        approved = bool(brief.inputs.get("approved", False))
        catalogue = gateway.call(
            "ml.training_catalogue", {"target": brief.context_keys.get("target", "")}
        )
        if not catalogue.ok:
            return _unavailable(
                brief,
                context,
                gateway,
                why=f"training catalogue unavailable ({catalogue.error})",
                payload=MlExperimentPayload().model_dump(),
            )
        config = dict(
            catalogue.output.get("configs", [{}])[0] if catalogue.output.get("configs") else {}
        )
        seeds = list(catalogue.output.get("seeds", []) or [])
        metrics: dict[str, float] = {}
        run_ids: list[str] = []
        approval_state = "not_requested"
        if approved and brief.inputs.get("run_training"):
            executed = gateway.call(
                "ml.training_execute",
                {"config": config, "seeds": seeds, "target": brief.context_keys.get("target", "")},
            )
            if executed.ok:
                metrics = {
                    str(key): float(value)
                    for key, value in (executed.output.get("metrics") or {}).items()
                    if isinstance(value, (int, float))
                }
                run_ids = [str(item) for item in executed.output.get("run_ids", []) or []]
                approval_state = "approved"
            else:
                approval_state = f"refused: {executed.error}"
        else:
            approval_state = "approval_required"
        payload = MlExperimentPayload(
            config_summary={
                key: value
                for key, value in config.items()
                if isinstance(value, (str, int, float, bool)) or value is None
            },
            seeds=seeds,
            metrics=metrics,
            baseline_run_id=(catalogue.output.get("baseline_run_id") or None),
            run_ids=run_ids,
            verdict=None if not metrics else "measured on the declared seeds",
            approval_state=approval_state,
        ).model_dump()
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK if metrics else ReportStatus.PARTIAL,
            answer=(
                f"Proposed {config.get('name', 'a training configuration')} "
                f"with {len(seeds)} seeds; "
                f"training {approval_state}."
            ),
            payload=payload,
            gateway=gateway,
            evidence=[EvidenceRef(evidence_id=item, kind="ml_run") for item in run_ids],
            limitations=[] if metrics else ["no metrics: training was not approved or not run"],
            confidence=0.65 if metrics else 0.3,
            next_action="obtain approval for the run, then compare against the baseline",
        )

    # -- HPC --------------------------------------------------------------
    def _hpc_scientist(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        workload = str(brief.inputs.get("workload") or "")
        if not workload:
            return _unavailable(
                brief,
                context,
                gateway,
                why="no registered workload was named; arbitrary commands are not accepted",
                payload=HpcPlanPayload().model_dump(),
            )
        items = int(brief.inputs.get("items", 10))
        estimate = gateway.call("hpc.estimate_resources", {"workload": workload, "items": items})
        plan = gateway.call("hpc.plan_workflow", {"workload": workload, "items": items})
        if not estimate.ok:
            return _unavailable(
                brief,
                context,
                gateway,
                why=f"resource estimate unavailable ({estimate.error})",
                payload=HpcPlanPayload().model_dump(),
            )
        estimates = [
            {
                "workload": workload,
                "items": items,
                "serial_seconds": estimate.output.get("estimated_serial_seconds"),
                "walltime_minutes": estimate.output.get("walltime_minutes"),
                "ram_mb": estimate.output.get("ram_mb"),
                "storage_mb": estimate.output.get("storage_mb"),
                "basis": "heuristic estimate from declared parameters; not a measurement",
            }
        ]
        submitted: list[dict[str, Any]] = []
        refused: list[dict[str, Any]] = []
        approval = brief.inputs.get("approval") or {}
        if brief.inputs.get("submission_disabled"):
            # A previous attempt already claimed a submission for this approval; re-running
            # the task must not send the job a second time.
            approval = {}
        for job in (plan.output.get("jobs") or []) if plan.ok else []:
            if not isinstance(job, dict):
                continue
            if approval.get("approved_by") and approval.get("job") == job.get("workload"):
                result = gateway.call(
                    "hpc.submit_job",
                    {
                        "workload": job.get("workload"),
                        "parameters": job.get("parameters", {}),
                        "approval": approval,
                    },
                )
                if result.ok:
                    submitted.append(
                        {
                            "job_id": result.output.get("job_id"),
                            "workload": job.get("workload"),
                            "approved_by": approval.get("approved_by"),
                        }
                    )
                else:
                    refused.append({"workload": job.get("workload"), "reason": result.error})
            else:
                refused.append(
                    {
                        "workload": job.get("workload"),
                        "reason": (
                            "submission already claimed in an earlier attempt"
                            if brief.inputs.get("submission_disabled")
                            else "no human approval recorded"
                        ),
                    }
                )
        payload = HpcPlanPayload(
            estimates=estimates,
            job_dag=[job for job in (plan.output.get("jobs") or []) if isinstance(job, dict)],
            approval_required=True,
            submitted_jobs=submitted,
            refused_jobs=refused,
        ).model_dump()
        limitations = ["estimates are heuristic, not measured runtimes"]
        if refused:
            limitations.append(f"{len(refused)} job(s) were not submitted without approval")
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK if submitted else ReportStatus.PARTIAL,
            answer=(
                f"Estimated {workload} at {estimates[0]['walltime_minutes']} min walltime; "
                f"{len(submitted)} submitted, {len(refused)} refused."
            ),
            payload=payload,
            gateway=gateway,
            evidence=[
                EvidenceRef(evidence_id=item, kind="estimate") for item in estimate.evidence_ids
            ],
            limitations=limitations,
            confidence=0.5 if submitted else 0.4,
            next_action="a human must approve each submission" if refused else "monitor the job",
        )

    # -- auditor ----------------------------------------------------------
    def _reproducibility_auditor(
        self, brief: WorkerBrief, context: WorkerContext, gateway: BudgetedGateway
    ) -> WorkerReport:
        from enzyme_x.workforce.contracts import CritiqueFinding
        from enzyme_x.workforce.contracts import WorkerReport as _Report

        prior = brief.inputs.get("prior_reports", [])
        bundle = gateway.call(
            "evidence.run_bundle", {"task_ids": [item.get("task_id") for item in prior]}
        )
        findings: list[CritiqueFinding] = []
        for item in prior:
            try:
                report = _Report.model_validate(item)
            except ValidationError:  # pragma: no cover - defensive
                findings.append(
                    CritiqueFinding(
                        code="unreadable_report",
                        severity="blocking",
                        subject=str(item.get("task_id", "unknown")),
                        message="a worker report could not be parsed, so it cannot be audited",
                    )
                )
                continue
            if report.role is not WorkforceRole.LITERATURE:
                continue
            for citation in report.citations:
                hits = scan_untrusted(citation.quoted_text or "")
                if hits:
                    findings.append(
                        CritiqueFinding(
                            code="prompt_injection_source",
                            severity="high",
                            subject=citation.source,
                            message=(
                                "source text contains instruction-shaped content: "
                                + ", ".join(hits)
                            ),
                            evidence_ids=[citation.evidence_id] if citation.evidence_id else [],
                        )
                    )
            for claim in (report.payload or {}).get("claims", []) or []:
                if isinstance(claim, dict) and not claim.get("citations"):
                    findings.append(
                        CritiqueFinding(
                            code="uncited_claim",
                            severity="high",
                            subject=report.task_id,
                            message="a literature claim carries no citation",
                        )
                    )
        blocking = [
            f"{finding.code}:{finding.subject}"
            for finding in findings
            if finding.severity == "blocking"
        ]
        payload = CritiquePayload(
            findings=findings,
            blocking=blocking,
            verdict="blocked" if blocking else ("pass_with_findings" if findings else "pass"),
            audited_reports=[str(item.get("task_id")) for item in prior],
        ).model_dump()
        return _base_report(
            brief,
            context,
            status=ReportStatus.OK,
            answer=(
                f"Audited {len(prior)} reports: {len(findings)} findings, {len(blocking)} blocking."
            ),
            payload=payload,
            gateway=gateway,
            limitations=[] if bundle.ok else ["the run bundle was not available for replay"],
            confidence=0.8,
            next_action="resolve blocking findings before publishing the synthesis",
        )


def gateway_from_callables(
    responses: Mapping[str, Any], *, unavailable: list[str] | None = None
) -> DictToolGateway:
    """Convenience builder used by tests and the CLI."""

    return DictToolGateway(responses, unavailable=unavailable)


__all__ = [
    "BudgetedGateway",
    "DeterministicExecutor",
    "DictToolGateway",
    "ToolCallResult",
    "ToolGateway",
    "WorkerExecutor",
    "gateway_from_callables",
]
