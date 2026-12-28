"""EGIR orchestrator (Phase 4 §3): Evidence-Gap Iteration Research.

One iteration = audit knowledge -> detect gaps -> plan questions ->
retrieve literature -> extract candidates -> verify -> audit ->
(re)build datasets -> train/evaluate -> compare -> synthesize ->
record progress. Sessions are resumable: completed steps (recorded in
``step_status``) are skipped on re-entry, and every step is transactional
at its own commit points so a crash never leaves half-applied evidence.

Trust invariants enforced here (not left to prompts):
- LLM output is advisory; verification is deterministic.
- Nothing becomes an Experiment without verification + auditor
  eligibility + a human/policy review decision (governance.apply_claim).
- Champion promotion follows governance.maybe_promote_champion defaults
  (human review unless explicitly enabled with margin).
- Contradictions are stored, never suppressed.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.enums import (
    CandidateClaimStatus,
    ResearchIterationResult,
    ResearchQuestionStatus,
    ResearchSessionState,
    ResearchTaskStatus,
)
from enzyme_x.database.models import Publication
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import (
    AgentExecution,
    CandidateClaim,
    DatasetChangeProposal,
    ResearchEvent,
    ResearchIteration,
    ResearchSearch,
    ResearchSession,
    ResearchTask,
)
from enzyme_x.research import gaps as gap_mod
from enzyme_x.research import planning as planning_mod
from enzyme_x.research import scoring
from enzyme_x.research.claims import candidate_dedup_key, persist_candidates
from enzyme_x.research.hypotheses import propose_hypotheses, refresh_hypothesis_statuses
from enzyme_x.research.retrieval import (
    EuropePMCSearcher,
    LiteratureSearcher,
    ingest_new_publications,
    rank_publications,
)
from enzyme_x.research.verification import verify_and_audit
from enzyme_x.research_agents.agents import (
    AgentRunner,
    candidates_from_llm_output,
    candidates_from_publication,
    protein_context,
)
from enzyme_x.research_agents.providers import ProviderRegistry
from enzyme_x.research_agents.schemas import (
    AuditorOutput,
    CriticOutput,
    ExtractionOutput,
    PredictorOutput,
    ProteinContextOutput,
    ResearcherPlanOutput,
    SynthesisOutput,
)
from enzyme_x.workflow.semantics import StopReason


def _now() -> datetime:
    return datetime.now(UTC)


#: Candidate identity lives in :mod:`enzyme_x.research.claims` so the workflow runner and
#: this orchestrator deduplicate the same way; the alias keeps older call sites working.
_dedup_key = candidate_dedup_key


class ResearchOrchestrator:
    """Runs bounded, resumable autonomous-research sessions."""

    def __init__(
        self,
        session: Session,
        settings: Settings | None = None,
        *,
        searcher: LiteratureSearcher | None = None,
        providers_config: dict[str, Any] | None = None,
    ) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.repo = ResearchRepository(session)
        self.searcher: LiteratureSearcher = searcher or EuropePMCSearcher()
        self.providers_config = providers_config
        self._llm_calls = 0
        #: Injected gateway/workforce/searcher for workflow-driven iterations. Empty means
        #: the workflow builds its own honest defaults (every tool unavailable).
        self.workflow_components: dict[str, Any] = {}

    # -- session lifecycle ---------------------------------------------------

    def create_session(
        self,
        objective: str,
        *,
        config: dict[str, Any] | None = None,
        correlation_id: str | None = None,
    ) -> ResearchSession:
        merged_config: dict[str, Any] = dict(config or {})
        if self.providers_config is not None:
            merged_config.setdefault("providers", self.providers_config)
        session_row = ResearchSession(
            objective=objective,
            status=ResearchSessionState.INITIALIZING.value,
            config=merged_config,
            budgets={
                "max_iterations": self.settings.research_max_iterations,
                "max_searches_per_iteration": self.settings.research_max_searches_per_iteration,
                "max_publications_per_iteration": (
                    self.settings.research_max_publications_per_iteration
                ),
                "max_llm_calls_per_session": self.settings.research_max_llm_calls_per_session,
                "max_retries": self.settings.research_max_retries,
                "plateau_rounds": self.settings.research_plateau_rounds,
            },
            llm_enabled=bool(merged_config.get("enabled") or self.settings.llm_enabled),
            correlation_id=correlation_id or f"research-{uuid.uuid4()}",
            started_at=_now(),
        )
        self.session.add(session_row)
        self.session.commit()
        self.session.refresh(session_row)
        session_row.baseline = scoring.all_indicators(self.session, session_row.id)
        self.session.commit()
        self._event(session_row.id, None, "session_created", {"objective": objective})
        self.session.commit()
        return session_row

    def cancel_session(self, session_id: str, *, reason: str = "") -> ResearchSession:
        row = self._require_session(session_id)
        row.status = ResearchSessionState.CANCELLED.value
        row.termination_reason = reason or "cancelled by operator"
        row.completed_at = _now()
        self._event(session_id, None, "session_cancelled", {"reason": row.termination_reason})
        self.session.commit()
        self.session.refresh(row)
        return row

    def _require_session(self, session_id: str) -> ResearchSession:
        row = self.repo.get_session(session_id)
        if row is None:
            from enzyme_x.core.exceptions import NotFoundError

            raise NotFoundError("research_session", session_id)
        return row

    def _event(
        self,
        session_id: str | None,
        iteration_id: str | None,
        event_type: str,
        payload: dict[str, Any],
        *,
        state_from: str | None = None,
        state_to: str | None = None,
    ) -> None:
        self.session.add(
            ResearchEvent(
                session_id=session_id,
                iteration_id=iteration_id,
                event_type=event_type,
                state_from=state_from,
                state_to=state_to,
                payload=payload,
            )
        )

    def _set_state(
        self, row: ResearchSession, new_state: str, iteration_id: str | None = None
    ) -> None:
        previous = row.status
        row.status = new_state
        self._event(
            row.id, iteration_id, "state_changed", {}, state_from=previous, state_to=new_state
        )

    # -- agent plumbing --------------------------------------------------------

    def _registry(self, session_row: ResearchSession) -> ProviderRegistry:
        config = dict(session_row.config or {})
        if "enabled" not in config:
            config["enabled"] = bool(self.settings.llm_enabled)
        config.setdefault("execution", {"request_timeout": self.settings.research_request_timeout})
        return ProviderRegistry(config, settings=self.settings)

    def _record_execution(self, payload: dict[str, Any]) -> None:
        execution = AgentExecution(
            session_id=payload["session_id"],
            iteration_id=payload.get("iteration_id"),
            task_id=payload.get("task_id"),
            agent_role=payload["agent_role"],
            provider_name=payload.get("provider_name") or "deterministic",
            model_id=payload.get("model_id"),
            model_revision=payload.get("model_revision"),
            endpoint_id=payload.get("endpoint_id"),
            prompt_name=payload.get("prompt_name"),
            prompt_version=payload.get("prompt_version"),
            input_schema_version=payload.get("input_schema_version") or "1.0.0",
            output_schema_version=payload.get("output_schema_version") or "1.0.0",
            generation_config=payload.get("generation_config") or {},
            input_summary=payload.get("input_summary") or {},
            output_summary=payload.get("output_summary") or {},
            token_usage=payload.get("token_usage") or {},
            runtime_ms=payload.get("runtime_ms"),
            validation_status=payload.get("validation_status") or "skipped",
            status=payload.get("status") or "skipped",
            error=payload.get("error"),
            correlation_id=payload.get("correlation_id"),
        )
        self.session.add(execution)
        self.session.flush()

    def _task(
        self,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        role: str,
        task_type: str,
        title: str,
        payload: dict[str, Any] | None = None,
    ) -> ResearchTask:
        task = ResearchTask(
            session_id=session_row.id,
            iteration_id=iteration.id,
            agent_role=role,
            task_type=task_type,
            title=title,
            status=ResearchTaskStatus.RUNNING.value,
            payload=payload or {},
            started_at=_now(),
            max_retries=self.settings.research_max_retries,
        )
        self.session.add(task)
        self.session.flush()
        return task

    def _finish_task(self, task: ResearchTask, result: dict[str, Any]) -> None:
        task.status = ResearchTaskStatus.COMPLETED.value
        task.result = result
        task.finished_at = _now()
        self.session.flush()

    def _run_agent(
        self,
        *,
        registry: ProviderRegistry,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        task: ResearchTask,
        role: str,
        payload: dict[str, Any],
        output_schema: Any,
    ) -> Any | None:
        budget_exhausted = self._llm_calls >= self.settings.research_max_llm_calls_per_session
        runner = AgentRunner(registry, recorder=self._record_execution)
        result = runner.run(
            role,
            payload=payload,
            output_schema=output_schema,
            session_id=session_row.id,
            iteration_id=iteration.id,
            task_id=task.id,
            correlation_id=session_row.correlation_id,
            llm_budget_exhausted=budget_exhausted,
        )
        if result.used_llm:
            self._llm_calls += 1
        return result.output

    # -- iteration steps ---------------------------------------------------------

    def _step(
        self,
        iteration: ResearchIteration,
        name: str,
        fn: Any,
    ) -> Any:
        steps = dict(iteration.step_status or {})
        if steps.get(name) == "completed":
            return steps.get(f"{name}_result")
        result = fn()
        steps = dict(iteration.step_status or {})
        steps[name] = "completed"
        steps[f"{name}_result"] = (
            result
            if isinstance(result, (dict, list, str, int, float, bool, type(None)))
            else str(result)
        )
        iteration.step_status = steps
        self.session.commit()
        return result

    def _persist_candidates(
        self,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        publication: Publication,
        candidates: list[dict[str, Any]],
        search_id: str | None,
    ) -> tuple[int, int, list[CandidateClaim]]:
        return persist_candidates(
            self.session,
            session_row,
            iteration,
            publication,
            candidates,
            search_id,
            repository=self.repo,
        )

    def run_iteration(self, session_id: str) -> ResearchIteration:
        session_row = self._require_session(session_id)
        if session_row.status in {
            ResearchSessionState.COMPLETED.value,
            ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
            ResearchSessionState.FAILED.value,
            ResearchSessionState.CANCELLED.value,
        }:
            from enzyme_x.core.exceptions import DataValidationError

            raise DataValidationError(
                "Session is in a terminal state and cannot run more iterations.",
                {"session_id": session_id, "status": session_row.status},
            )
        if session_row.status == ResearchSessionState.PAUSED.value:
            raise DataValidationError(
                "Session is paused; resume it before running another iteration.",
                {"session_id": session_id},
            )
        number = int(session_row.current_iteration or 0) + 1
        iteration = self.repo.iteration_by_number(session_row.id, number)
        if iteration is None:
            iteration = ResearchIteration(
                session_id=session_row.id,
                number=number,
                state=ResearchSessionState.AUDITING_KNOWLEDGE.value,
                objective=session_row.objective,
                indicators_before=scoring.all_indicators(self.session, session_row.id),
                started_at=_now(),
            )
            self.session.add(iteration)
            self.session.commit()
            self.session.refresh(iteration)
        registry = self._registry(session_row)
        self._llm_calls = len(
            [
                e
                for e in self.repo.executions_for(session_row.id, limit=1000)
                if e.provider_name not in {"deterministic"}
            ]
        )
        stats: dict[str, Any] = {"llm_calls_start": self._llm_calls}

        try:
            # Milestone 10: a session may declare a workflow, in which case this iteration
            # is driven by the workflow runner. EGIR keeps the iteration row, the state
            # machine, the tasks, the events and the final classification.
            if (session_row.config or {}).get("workflow"):
                from enzyme_x.workflow.runner import WorkflowIterationRunner

                outcome = WorkflowIterationRunner(self, **self.workflow_components).run(
                    session_row, iteration
                )
                return self._finalise_iteration(
                    session_row, iteration, outcome["card"], outcome["stats"]
                )

            # 1. Gap detection + persistence.
            def _gaps() -> dict[str, Any]:
                self._set_state(
                    session_row, ResearchSessionState.IDENTIFYING_GAPS.value, iteration.id
                )
                detected = gap_mod.detect_gaps(self.session)
                persisted = gap_mod.persist_gaps(
                    self.session, session_row.id, detected, iteration_number=number
                )
                self._event(session_row.id, iteration.id, "gaps_detected", persisted)
                task = self._task(
                    session_row, iteration, "supervisor", "gap_detection", "Detect knowledge gaps"
                )
                self._finish_task(task, persisted)
                self.session.commit()
                return persisted

            gap_stats = self._step(iteration, "gap_detection", _gaps)
            stats["gaps"] = gap_stats

            # 2. Planning (deterministic templates win; LLM may propose extras).
            def _planning() -> dict[str, Any]:
                self._set_state(
                    session_row, ResearchSessionState.PLANNING_RESEARCH.value, iteration.id
                )
                open_gaps = [
                    g
                    for g in self.repo.gaps_for(session_row.id, limit=100)
                    if g.status not in {"resolved", "archived"}
                ]
                max_q = 3
                questions = planning_mod.plan_questions(
                    self.session, session_row.id, iteration.id, open_gaps, max_questions=max_q
                )
                task = self._task(
                    session_row, iteration, "supervisor", "planning", "Plan research questions"
                )
                payload = {
                    "objective": session_row.objective,
                    "gaps": [
                        {"gap_key": g.gap_key, "title": g.title, "category": g.category}
                        for g in open_gaps[:max_q]
                    ],
                }
                output = self._run_agent(
                    registry=registry,
                    session_row=session_row,
                    iteration=iteration,
                    task=task,
                    role="supervisor",
                    payload=payload,
                    output_schema=ResearcherPlanOutput,
                )
                advisory_queries = []
                if output is not None:
                    advisory_queries = [q.query for q in output.queries]
                self._finish_task(
                    task,
                    {"questions_planned": len(questions), "advisory_queries": advisory_queries},
                )
                self.session.commit()
                return {"questions_planned": len(questions), "advisory_queries": advisory_queries}

            plan_stats = self._step(iteration, "planning", _planning)
            stats["planning"] = plan_stats

            # 3. Retrieval + extraction + verification/audit per question.
            def _retrieval() -> dict[str, Any]:
                self._set_state(
                    session_row, ResearchSessionState.RETRIEVING_EVIDENCE.value, iteration.id
                )
                questions = [
                    q
                    for q in self.repo.questions_for(session_row.id, limit=50)
                    if q.status == ResearchQuestionStatus.PLANNED.value
                ][:3]
                totals: dict[str, Any] = {
                    "searches": 0,
                    "new_publications": 0,
                    "duplicates": 0,
                    "candidates_created": 0,
                    "candidates_duplicate": 0,
                    "claims": [],
                    "publications_processed": 0,
                }
                seen_queries: set[str] = {
                    s.query.lower() for s in self.repo.searches_for(session_row.id, limit=500)
                }
                for question in questions:
                    question.status = ResearchQuestionStatus.EXECUTED.value
                    queries = list(question.search_queries or [])
                    for query in queries[:2]:
                        if query.lower() in seen_queries:
                            continue
                        seen_queries.add(query.lower())
                        if totals["searches"] >= self.settings.research_max_searches_per_iteration:
                            break
                        search_row = ResearchSearch(
                            session_id=session_row.id,
                            iteration_id=iteration.id,
                            question_id=question.id,
                            provider=getattr(self.searcher, "provider_name", "unknown"),
                            query=query,
                            query_hash=hashlib.sha256(query.lower().encode()).hexdigest(),
                            parameters={
                                "limit": self.settings.research_max_publications_per_iteration
                            },
                        )
                        self.session.add(search_row)
                        self.session.flush()
                        task = self._task(
                            session_row,
                            iteration,
                            "researcher",
                            "literature_search",
                            f"Search: {query[:80]}",
                            {"query": query},
                        )
                        output = self._run_agent(
                            registry=registry,
                            session_row=session_row,
                            iteration=iteration,
                            task=task,
                            role="researcher",
                            payload={"question": question.question, "query": query},
                            output_schema=ResearcherPlanOutput,
                        )
                        _ = output  # advisory only; execution uses planned queries
                        try:
                            records = self.searcher.search(
                                query, limit=self.settings.research_max_publications_per_iteration
                            )
                        except Exception as exc:  # noqa: BLE001 - record and continue
                            search_row.error = str(exc)[:500]
                            search_row.result_count = 0
                            self.session.commit()
                            self._finish_task(task, {"error": search_row.error})
                            self.session.commit()
                            continue
                        terms = [t for t in query.replace(":", " ").split() if len(t) > 2]
                        records = rank_publications(records, query_terms=terms)
                        ingest = ingest_new_publications(self.session, records)
                        search_row.result_count = len(records)
                        search_row.new_count = ingest["new_count"]
                        search_row.duplicate_count = ingest["duplicate_count"]
                        search_row.returned_refs = [
                            {"title": p.title, "doi": p.doi, "pmid": p.pmid}
                            for p in ingest["ingested"]
                        ]
                        totals["searches"] += 1
                        totals["new_publications"] += ingest["new_count"]
                        totals["duplicates"] += ingest["duplicate_count"]
                        self._finish_task(
                            task,
                            {"new": ingest["new_count"], "duplicates": ingest["duplicate_count"]},
                        )
                        self.session.commit()

                        # Extraction for newly ingested + already stored matches.
                        for publication in ingest["ingested"][
                            : self.settings.research_max_publications_per_iteration
                        ]:
                            if (
                                totals["publications_processed"]
                                >= self.settings.research_max_publications_per_iteration
                            ):
                                break
                            totals["publications_processed"] += 1
                            self._extract_for_publication(
                                registry, session_row, iteration, publication, search_row.id, totals
                            )
                    # Question answered if it produced any processed publication.
                    question.status = ResearchQuestionStatus.INCONCLUSIVE.value
                    question.result = {"searches_run": True}
                    self.session.commit()
                return totals

            retrieval_stats = self._step(iteration, "retrieval_extraction", _retrieval)
            stats["retrieval"] = retrieval_stats

            # 4. Protein context + predictor analysis (advisory, read-only).
            def _context_predictor() -> dict[str, Any]:
                self._set_state(
                    session_row, ResearchSessionState.EVALUATING_MODELS.value, iteration.id
                )
                claims = self.repo.claims_for(session_row.id, limit=500)
                protein_ids = sorted({c.protein_id for c in claims if c.protein_id})[:10]
                contexts: dict[str, Any] = {}
                for protein_id in protein_ids:
                    from enzyme_x.database.models import Protein

                    protein = self.session.get(Protein, protein_id)
                    if protein is None:
                        continue
                    ctx = protein_context(self.session, protein)
                    contexts[protein_id] = ctx
                    task = self._task(
                        session_row,
                        iteration,
                        "protein_analyst",
                        "protein_context",
                        f"Context for {protein.uniprot_accession or protein_id}",
                    )
                    output = self._run_agent(
                        registry=registry,
                        session_row=session_row,
                        iteration=iteration,
                        task=task,
                        role="protein_analyst",
                        payload={"protein_context": ctx},
                        output_schema=ProteinContextOutput,
                    )
                    _ = output
                    self._finish_task(
                        task, {"resolved": ctx["resolved"], "experiments": ctx["experiment_count"]}
                    )
                    self.session.commit()
                # Predictor findings from Phase 3 scorecard gaps near weak signal.
                task = self._task(
                    session_row,
                    iteration,
                    "predictor",
                    "predictive_analysis",
                    "Predictive analysis",
                )
                indicators = scoring.predictive_indicators(self.session)
                output = self._run_agent(
                    registry=registry,
                    session_row=session_row,
                    iteration=iteration,
                    task=task,
                    role="predictor",
                    payload={"predictive_indicators": indicators},
                    output_schema=PredictorOutput,
                )
                findings = []
                if output is not None:
                    findings = [f.model_dump(mode="json") for f in output.findings]
                self._finish_task(task, {"findings": findings, "targets": list(indicators)})
                self.session.commit()
                stats["predictor_findings"] = findings
                return {"contexts": len(contexts), "predictor_findings": findings}

            self._step(iteration, "protein_context_predictor", _context_predictor)

            # 5. Hypotheses from gaps + contradictions + predictor findings.
            def _hypotheses() -> dict[str, Any]:
                open_gaps = [
                    g
                    for g in self.repo.gaps_for(session_row.id, limit=50)
                    if g.status not in {"resolved", "archived"}
                ]
                contradictions = [
                    c
                    for c in self.repo.claims_for(session_row.id, limit=200)
                    if c.status == CandidateClaimStatus.CONTRADICTORY.value
                ][:3]
                created = propose_hypotheses(
                    self.session,
                    session_row.id,
                    gaps=open_gaps,
                    contradictions=contradictions,
                    predictor_findings=stats.get("predictor_findings") or [],
                )
                refreshed = refresh_hypothesis_statuses(self.session, session_row.id)
                return {"proposed": len(created), "refreshed": refreshed}

            stats["hypotheses"] = self._step(iteration, "hypotheses", _hypotheses)

            # 6. Dataset rebuild + retrain + promotion policy (Phase 3 services).
            def _modeling() -> dict[str, Any]:
                self._set_state(
                    session_row, ResearchSessionState.UPDATING_KNOWLEDGE.value, iteration.id
                )
                from enzyme_x.prediction.service import PredictionService
                from enzyme_x.prediction.targets.registry import list_targets

                service = PredictionService(self.session, self.settings)
                applied_count = len(
                    [
                        c
                        for c in self.repo.claims_for(session_row.id, limit=500)
                        if c.applied_experiment_id
                    ]
                )
                modeling: dict[str, Any] = {
                    "applied_claims_before_rebuild": applied_count,
                    "datasets": {},
                    "training": {},
                    "promotion": {},
                }
                service.register_targets()
                for target in list_targets(enabled_only=True):
                    built = service.build_dataset(target.id)
                    modeling["datasets"][target.id] = {
                        "status": built.get("status"),
                        "observations": built.get("observation_count"),
                    }
                    if built.get("status") == "ready":
                        trained = service.train_runs(
                            target_key=target.id,
                            model_keys=None,
                            split_strategy="sequence_cluster",
                        )
                        modeling["training"][target.id] = {
                            "status": trained.get("status"),
                            "runs": len(trained.get("runs") or []),
                        }
                from enzyme_x.research.governance import maybe_promote_champion

                modeling["promotion"] = maybe_promote_champion(
                    self.session, settings=self.settings, session_id=session_row.id
                )
                self._event(session_row.id, iteration.id, "modeling_completed", modeling)
                self.session.commit()
                return modeling

            stats["modeling"] = self._step(iteration, "modeling", _modeling)

            # 7. Comparison + synthesis.
            def _synthesis() -> dict[str, Any]:
                self._set_state(
                    session_row, ResearchSessionState.COMPARING_RESULTS.value, iteration.id
                )
                after = scoring.all_indicators(self.session, session_row.id)
                card = scoring.scorecard(iteration.indicators_before or {}, after)
                iteration.indicators_after = after
                iteration.scorecard = card
                task = self._task(
                    session_row, iteration, "synthesizer", "synthesis", "Synthesize iteration"
                )
                output = self._run_agent(
                    registry=registry,
                    session_row=session_row,
                    iteration=iteration,
                    task=task,
                    role="synthesizer",
                    payload={"scorecard": card, "indicators_after": after},
                    output_schema=SynthesisOutput,
                )
                synth: dict[str, Any] = {"scorecard": card}
                if output is not None:
                    synth["llm"] = output.model_dump(mode="json")
                else:
                    synth["findings"] = [
                        f"evidence={card['evidence']}, dataset_quality={card['dataset_quality']}, "
                        f"prediction_quality={card['prediction_quality']}, "
                        f"uncertainty={card['uncertainty']}"
                    ]
                    synth["limitations"] = (
                        ["Deterministic mode: no LLM synthesis was generated."]
                        if not self.settings.llm_enabled
                        else []
                    )
                iteration.synthesis = synth
                self._finish_task(task, {"evidence": card["evidence"]})
                self.session.commit()
                return card

            card = self._step(iteration, "synthesis", _synthesis) or {}

            # 8. Result classification + proposal + bookkeeping.
            return self._finalise_iteration(session_row, iteration, card, stats)
        except Exception as exc:  # noqa: BLE001 - persist failure state, re-raise
            self._fail_iteration(session_row, iteration, exc)
            raise

    # -- iteration bookkeeping ------------------------------------------------
    def _finalise_iteration(
        self,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        card: dict[str, Any],
        stats: dict[str, Any],
    ) -> ResearchIteration:
        """Classify the iteration, persist it, and apply a workflow stop if one was declared."""

        result_value, progressed = self._classify_result(card, stats)
        iteration.result = result_value
        iteration.state = ResearchSessionState.COMPLETED.value
        iteration.ended_at = _now()
        session_row.current_iteration = int(iteration.number)
        self._set_state(session_row, ResearchSessionState.SYNTHESIZING.value, iteration.id)
        self._maybe_create_proposal(session_row, iteration, stats)
        self._event(
            session_row.id,
            iteration.id,
            "iteration_completed",
            {"result": result_value, "progressed": progressed, "stats": stats},
        )
        stop_reason = stats.get("workflow_stop")
        if stop_reason:
            self._apply_workflow_stop(session_row, iteration, str(stop_reason))
        self.session.commit()
        self.session.refresh(iteration)
        return iteration

    def _apply_workflow_stop(
        self, session_row: ResearchSession, iteration: ResearchIteration, reason: str
    ) -> None:
        """A workflow that declares a stop ends the session here, with its reason kept."""

        if reason == StopReason.OBJECTIVE_SATISFIED.value:
            session_row.status = ResearchSessionState.COMPLETED.value
            session_row.completed_at = _now()
        elif reason == StopReason.APPROVAL_UNAVAILABLE.value:
            # The iteration stopped for a named human approval. The work done is kept, the
            # session waits, and the same iteration resumes once the approval is recorded —
            # so the iteration counter is left where re-entry finds this row again.
            session_row.status = ResearchSessionState.PAUSED.value
            session_row.current_iteration = max(int(iteration.number) - 1, 0)
        else:
            session_row.status = ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value
            session_row.completed_at = _now()
        session_row.termination_reason = f"workflow stop: {reason}"
        self._event(
            session_row.id,
            iteration.id,
            "session_completed",
            {"reason": session_row.termination_reason, "workflow": True},
        )

    def _fail_iteration(
        self,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        exc: BaseException,
    ) -> None:
        self.session.rollback()
        iteration.state = ResearchSessionState.FAILED.value
        iteration.result = f"failed: {exc}"[:500]
        iteration.ended_at = _now()
        self._event(session_row.id, iteration.id, "iteration_failed", {"error": str(exc)[:500]})
        session_row.status = ResearchSessionState.FAILED.value
        session_row.termination_reason = f"iteration {iteration.number} failed: {exc}"[:500]
        session_row.completed_at = _now()
        self.session.commit()

    def _extract_for_publication(
        self,
        registry: ProviderRegistry,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        publication: Publication,
        search_id: str | None,
        totals: dict[str, Any],
    ) -> None:
        from enzyme_x.core.schemas import PublicationRecord

        # Rebuild a PublicationRecord view from the stored ORM row.
        record = PublicationRecord(
            source="europe_pmc",
            source_id=publication.source_id or publication.id,
            title=publication.title,
            abstract=publication.abstract,
            doi=publication.doi,
            pmid=publication.pmid,
            pmcid=publication.pmcid,
            publication_year=publication.publication_year,
            citation_metadata=dict(publication.citation_metadata or {}),
            raw_payload={},
        )
        task = self._task(
            session_row,
            iteration,
            "extractor",
            "extraction",
            f"Extract from {(publication.title or publication.id)[:80]}",
        )
        candidates = candidates_from_publication(self.session, record)
        output = self._run_agent(
            registry=registry,
            session_row=session_row,
            iteration=iteration,
            task=task,
            role="extractor",
            payload={
                "title": publication.title,
                "abstract": publication.abstract,
                "doi": publication.doi,
            },
            output_schema=ExtractionOutput,
        )
        if output is not None:
            candidates.extend(candidates_from_llm_output(self.session, list(output.claims)))
        created, duplicates, claims = self._persist_candidates(
            session_row, iteration, publication, candidates, search_id
        )
        totals["candidates_created"] += created
        totals["candidates_duplicate"] += duplicates

        # Critic + Auditor advisory LLM passes (deterministic result wins).
        if claims:
            critic_task = self._task(
                session_row, iteration, "critic", "claim_critique", "Critique claims"
            )
            self._run_agent(
                registry=registry,
                session_row=session_row,
                iteration=iteration,
                task=critic_task,
                role="critic",
                payload={
                    "claims": [
                        {
                            "claim_type": c.claim_type,
                            "endpoint": c.endpoint,
                            "value": c.value,
                            "unit": c.unit,
                            "extracted_text": (c.extracted_text or "")[:500],
                        }
                        for c in claims
                    ]
                },
                output_schema=CriticOutput,
            )
            self._finish_task(critic_task, {"claims": len(claims)})
            auditor_task = self._task(
                session_row, iteration, "auditor", "eligibility_audit", "Audit eligibility"
            )
            self._run_agent(
                registry=registry,
                session_row=session_row,
                iteration=iteration,
                task=auditor_task,
                role="auditor",
                payload={"claims_count": len(claims)},
                output_schema=AuditorOutput,
            )
            self._finish_task(auditor_task, {"claims": len(claims)})

        # Deterministic verification + audit for every new claim.
        for claim in claims:
            verify_and_audit(self.session, claim)
            totals.setdefault("claims", []).append(claim.id)
        self._finish_task(task, {"created": created, "duplicates": duplicates})
        self.session.commit()

    def _classify_result(self, card: dict[str, Any], stats: dict[str, Any]) -> tuple[str, bool]:
        retrieval = stats.get("retrieval") or {}
        if card.get("evidence") == "improved" or (retrieval.get("candidates_created") or 0) > 0:
            if card.get("evidence") == "improved":
                pass
            result = ResearchIterationResult.NEW_EVIDENCE_DISCOVERED.value
            progressed = True
        elif card.get("dataset_quality") == "improved":
            result = ResearchIterationResult.DATA_QUALITY_IMPROVED.value
            progressed = True
        elif card.get("prediction_quality") == "improved":
            result = ResearchIterationResult.PREDICTIVE_PERFORMANCE_IMPROVED.value
            progressed = True
        elif card.get("uncertainty") == "reduced":
            result = ResearchIterationResult.UNCERTAINTY_REDUCED.value
            progressed = True
        elif (retrieval.get("candidates_created") or 0) == 0 and (
            retrieval.get("new_publications") or 0
        ) == 0:
            result = ResearchIterationResult.NO_MEANINGFUL_PROGRESS.value
            progressed = False
        else:
            result = ResearchIterationResult.INCONCLUSIVE.value
            progressed = False
        if (card.get("deltas") or {}).get("contradictory_claims", 0) > 0 and not progressed:
            result = ResearchIterationResult.CONTRADICTION_IDENTIFIED.value
        return result, progressed

    def _maybe_create_proposal(
        self,
        session_row: ResearchSession,
        iteration: ResearchIteration,
        stats: dict[str, Any],
    ) -> None:
        applied = [
            c for c in self.repo.claims_for(session_row.id, limit=500) if c.applied_experiment_id
        ]
        if not applied:
            return
        existing = [
            p for p in self.repo.proposals_for(session_row.id) if p.iteration_id == iteration.id
        ]
        if existing:
            return
        modeling = stats.get("modeling") or {}
        proposal = DatasetChangeProposal(
            session_id=session_row.id,
            iteration_id=iteration.id,
            added_experiment_ids=[
                c.applied_experiment_id for c in applied if c.applied_experiment_id
            ],
            added_claim_ids=[c.id for c in applied],
            validation_report={"modeling": modeling, "scorecard": iteration.scorecard or {}},
            approval_status="proposed",
            reason=(
                "Applied candidate claims changed the trusted experiment set; "
                "dataset rebuild recorded for review."
            ),
        )
        self.session.add(proposal)
        self.session.flush()

    def run(self, session_id: str, *, max_iterations: int | None = None) -> ResearchSession:
        session_row = self._require_session(session_id)
        limit = int(
            max_iterations if max_iterations is not None else self.settings.research_max_iterations
        )
        # Resume: a session that previously hit its iteration cap may be
        # continued when a higher cap is supplied (cancelled/failed stay terminal).
        if (
            session_row.status
            in {
                ResearchSessionState.COMPLETED.value,
                ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
            }
            and int(session_row.current_iteration or 0) < limit
        ):
            self._set_state(session_row, ResearchSessionState.AUDITING_KNOWLEDGE.value)
            session_row.termination_reason = None
            session_row.completed_at = None
            self.session.commit()
            session_row = self._require_session(session_id)
        plateau = 0
        last_result: str | None = None
        while int(session_row.current_iteration or 0) < limit:
            iteration = self.run_iteration(session_row.id)
            session_row = self._require_session(session_id)
            last_result = iteration.result
            if session_row.status in {
                ResearchSessionState.COMPLETED.value,
                ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
                ResearchSessionState.FAILED.value,
                ResearchSessionState.CANCELLED.value,
                ResearchSessionState.PAUSED.value,
            }:
                # The workflow declared a stop (budget, approval, plateau, no evidence...).
                break
            if iteration.result == ResearchIterationResult.NO_MEANINGFUL_PROGRESS.value:
                plateau += 1
            else:
                plateau = 0
            if plateau >= self.settings.research_plateau_rounds:
                session_row.status = ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value
                session_row.termination_reason = (
                    f"plateau: {plateau} consecutive iterations without meaningful progress"
                )
                session_row.completed_at = _now()
                self._event(
                    session_row.id,
                    iteration.id,
                    "session_completed",
                    {"reason": session_row.termination_reason},
                )
                self.session.commit()
                break
        else:
            session_row = self._require_session(session_id)
            if session_row.status not in {
                ResearchSessionState.COMPLETED.value,
                ResearchSessionState.COMPLETED_WITH_LIMITATIONS.value,
                ResearchSessionState.FAILED.value,
                ResearchSessionState.CANCELLED.value,
            }:
                session_row.status = ResearchSessionState.COMPLETED.value
                session_row.termination_reason = (
                    f"max_iterations_reached ({limit}); last_result={last_result}"
                )
                session_row.completed_at = _now()
                self._event(
                    session_row.id,
                    None,
                    "session_completed",
                    {"reason": session_row.termination_reason},
                )
                self.session.commit()
        self.session.refresh(session_row)
        return session_row

    # -- reporting ---------------------------------------------------------------

    def session_summary(self, session_id: str) -> dict[str, Any]:
        row = self._require_session(session_id)
        return {
            "session_id": row.id,
            "objective": row.objective,
            "status": row.status,
            "current_iteration": row.current_iteration,
            "termination_reason": row.termination_reason,
            "llm_enabled": row.llm_enabled,
            "correlation_id": row.correlation_id,
            "started_at": row.started_at.isoformat() if row.started_at else None,
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
            "iterations": [
                {
                    "number": it.number,
                    "result": it.result,
                    "state": it.state,
                    "scorecard": it.scorecard,
                    "synthesis": it.synthesis,
                }
                for it in self.repo.iterations_for(session_id)
            ],
            "indicators": scoring.all_indicators(self.session, session_id),
            "open_gaps": len(
                [
                    g
                    for g in self.repo.gaps_for(session_id, limit=500)
                    if g.status not in {"resolved", "archived"}
                ]
            ),
            "claims_by_status": _counts(
                [c.status for c in self.repo.claims_for(session_id, limit=1000)]
            ),
            "pending_human_review": len(
                self.repo.claims_for(session_id, review_status="pending", limit=1000)
            ),
        }


def _counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts
