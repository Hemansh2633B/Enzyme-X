"""Controlled iteration: progress classification, plateau detection and the stop decision.

Four things get conflated in most "autonomous research" loops, and each of them is counted
separately here:

* **research progress** — new verified evidence, contradictions surfaced, gaps resolved;
* **new data** — measurements that entered the trusted set, or dataset coverage that grew;
* **model improvement** — a real metric improvement or a narrower uncertainty;
* **documentation** — a better report over the *same* records.

Only the first three count as movement for plateau detection. A loop that keeps rewriting
its dossier is not making progress, and saying otherwise is how an autonomous run talks
itself into another iteration forever.

The stop decision is a precedence list, not a score: budget, approvals, evidence, duplicate
searches, repeated failures, plateau, diminishing returns, objective met, iteration cap. It
always returns a :class:`StopReason`, so a stopped run can explain itself.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from typing import Any

from enzyme_x.workflow.contracts import (
    DiscoveryReport,
    FalsifiableQuestion,
    IterationDecision,
    ProgressItem,
    ProgressRecord,
    Scope,
    VerificationReport,
)
from enzyme_x.workflow.semantics import (
    SCIENTIFIC_PROGRESS,
    IterationVerdict,
    ProgressKind,
    StageStatus,
    StopReason,
    headline,
)

#: Weight used only to compare *how much* science an iteration did against the previous one.
PROGRESS_WEIGHTS: dict[str, float] = {
    ProgressKind.RESEARCH_PROGRESS.value: 3.0,
    ProgressKind.NEW_DATA.value: 2.0,
    ProgressKind.MODEL_IMPROVEMENT.value: 2.0,
    ProgressKind.DOCUMENTATION.value: 0.0,
    ProgressKind.NONE.value: 0.0,
}


def query_signature(query: str) -> str:
    """Normalised signature used to detect a repeated search."""

    normalised = " ".join(query.lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:32]


def classify_progress(
    *,
    iteration: int,
    verification: VerificationReport | None = None,
    discovery: DiscoveryReport | None = None,
    applied_experiment_ids: Sequence[str] = (),
    resolved_gap_keys: Sequence[str] = (),
    scorecard: dict[str, Any] | None = None,
    metric_improvements: Sequence[str] = (),
    dossier_written: bool = False,
    extra_items: Sequence[ProgressItem] = (),
    note: str = "",
) -> ProgressRecord:
    """Turn one iteration's typed results into a per-kind progress record."""

    items: list[ProgressItem] = []
    verification = verification or VerificationReport()
    discovery = discovery or DiscoveryReport()
    card = dict(scorecard or {})

    if verification.verified_claim_ids:
        items.append(
            ProgressItem(
                kind=ProgressKind.RESEARCH_PROGRESS,
                statement=(
                    f"{len(verification.verified_claim_ids)} candidate claim(s) verified against "
                    "their source"
                ),
                evidence_ids=list(verification.verified_claim_ids),
            )
        )
    if verification.contradictory_claim_ids:
        items.append(
            ProgressItem(
                kind=ProgressKind.RESEARCH_PROGRESS,
                statement=(
                    f"{len(verification.contradictory_claim_ids)} contradiction(s) surfaced "
                    "between independent sources"
                ),
                evidence_ids=list(verification.contradictory_claim_ids),
            )
        )
    if resolved_gap_keys:
        items.append(
            ProgressItem(
                kind=ProgressKind.RESEARCH_PROGRESS,
                statement=f"{len(resolved_gap_keys)} knowledge gap(s) resolved",
                record_ids=list(resolved_gap_keys),
            )
        )
    if applied_experiment_ids:
        items.append(
            ProgressItem(
                kind=ProgressKind.NEW_DATA,
                statement=(
                    f"{len(applied_experiment_ids)} reviewed measurement(s) entered the trusted "
                    "experiment set"
                ),
                record_ids=list(applied_experiment_ids),
            )
        )
    if card.get("dataset_quality") == "improved":
        items.append(
            ProgressItem(
                kind=ProgressKind.NEW_DATA,
                statement="dataset coverage or quality improved",
            )
        )
    if card.get("prediction_quality") == "improved":
        items.append(
            ProgressItem(
                kind=ProgressKind.MODEL_IMPROVEMENT,
                statement="model metric improved against the recorded baseline",
            )
        )
    if card.get("uncertainty") == "reduced":
        items.append(
            ProgressItem(
                kind=ProgressKind.MODEL_IMPROVEMENT,
                statement="prediction uncertainty narrowed",
            )
        )
    for statement in metric_improvements:
        items.append(ProgressItem(kind=ProgressKind.MODEL_IMPROVEMENT, statement=statement[:400]))
    if dossier_written and not items:
        items.append(
            ProgressItem(
                kind=ProgressKind.DOCUMENTATION,
                statement=(
                    "a dossier was produced over the existing records; no new evidence, data or "
                    "model change"
                ),
            )
        )
    items.extend(extra_items)

    counts = {
        kind.value: len([item for item in items if item.kind is kind]) for kind in ProgressKind
    }
    kinds = [item.kind.value for item in items]
    record = ProgressRecord(
        iteration=iteration,
        items=items,
        headline=headline(kinds),
        scientifically_progressive=any(kind in SCIENTIFIC_PROGRESS for kind in kinds),
        research_progress=counts[ProgressKind.RESEARCH_PROGRESS.value],
        new_data=counts[ProgressKind.NEW_DATA.value],
        model_improvement=counts[ProgressKind.MODEL_IMPROVEMENT.value],
        documentation=counts[ProgressKind.DOCUMENTATION.value],
        note=note
        or (
            "documentation-only iterations do not reset a plateau"
            if kinds and not any(kind in SCIENTIFIC_PROGRESS for kind in kinds)
            else ""
        ),
    )
    return record


def progress_value(record: ProgressRecord) -> float:
    """A comparable magnitude for diminishing-returns detection (never shown as a score)."""

    return sum(PROGRESS_WEIGHTS.get(item.kind.value, 0.0) for item in record.items)


def consecutive_non_progress(history: Sequence[ProgressRecord]) -> int:
    """How many of the most recent iterations did no science."""

    count = 0
    for record in reversed(list(history)):
        if record.scientifically_progressive:
            break
        count += 1
    return count


def detect_plateau(history: Sequence[ProgressRecord], *, window: int = 2) -> dict[str, Any]:
    """Plateau when the last ``window`` iterations made no scientific movement."""

    streak = consecutive_non_progress(history)
    return {
        "plateau": streak >= window,
        "consecutive_without_progress": streak,
        "window": window,
        "iterations": [record.iteration for record in history[-window:]],
        "note": "a plateau is about evidence, data and models — not about reporting",
    }


def detect_diminishing_returns(
    history: Sequence[ProgressRecord], *, window: int = 3
) -> dict[str, Any]:
    """Progress magnitude that keeps falling: more effort, less science."""

    values = [progress_value(record) for record in history]
    if len(values) < window:
        return {"diminishing": False, "values": values, "window": window}
    recent = values[-window:]
    strictly_falling = all(
        later < earlier for earlier, later in zip(recent[:-1], recent[1:], strict=False)
    )
    return {
        "diminishing": strictly_falling and recent[-1] < recent[0] * 0.5,
        "values": values,
        "window": window,
        "recent": recent,
    }


def duplicate_queries(queries: Iterable[str], *, already: Iterable[str]) -> dict[str, Any]:
    """Which proposed queries were already run (exactly, after normalisation)."""

    seen = {query_signature(query) for query in already}
    duplicated = [query for query in queries if query_signature(query) in seen]
    fresh = [query for query in queries if query_signature(query) not in seen]
    return {
        "duplicated": duplicated,
        "fresh": fresh,
        "all_duplicated": bool(queries) and not fresh,
        "seen": len(seen),
    }


def count_stage_failures(
    history: Sequence[dict[str, str]], *, stages: Iterable[str]
) -> dict[str, int]:
    """How often each stage ended ``failed``/``unavailable`` across iterations."""

    wanted = set(stages)
    counts: dict[str, int] = {}
    for statuses in history:
        for stage, status in statuses.items():
            if stage not in wanted:
                continue
            if status in {StageStatus.FAILED.value, StageStatus.UNAVAILABLE.value}:
                counts[stage] = counts.get(stage, 0) + 1
    return counts


def next_task(
    scope: Scope,
    *,
    searched_queries: Iterable[str] = (),
    open_questions: Sequence[str] = (),
) -> tuple[str | None, list[str]]:
    """Pick the next question from *previous results*, not the same broad search.

    Open questions come first (they are what the last iteration failed to answer), then the
    scope's unanswered falsifiable questions, then unresolved gaps. A question whose only
    candidate query has already been searched yields no query, so the loop cannot spin.
    """

    seen = {query_signature(query) for query in searched_queries}
    candidates: list[str] = []
    for question in scope.falsifiable_questions:
        if question.status == "open":
            candidates.append(question.question)
    candidates.extend(open_questions)
    for candidate in candidates:
        query = f"{candidate} {scope.objective}".strip()
        if query_signature(query) not in seen:
            return candidate, [query]
    if candidates:
        return candidates[0], []
    return None, []


def unanswered_questions(scope: Scope) -> list[str]:
    return [
        question.question
        for question in scope.falsifiable_questions
        if question.status in {"open", "unresolved"}
    ]


def answer_questions(
    scope: Scope, *, verification: VerificationReport
) -> tuple[list[FalsifiableQuestion], list[str]]:
    """Mark questions answered where the iteration produced verified evidence.

    A question is only marked answered when *verified* claims exist for this iteration; an
    unverified candidate never closes a question.
    """

    updated: list[FalsifiableQuestion] = []
    still_open: list[str] = []
    for question in scope.falsifiable_questions:
        if question.status == "answered":
            updated.append(question)
            continue
        if verification.verified_claim_ids:
            updated.append(
                question.model_copy(
                    update={
                        "status": "answered",
                        "answer": (
                            f"{len(verification.verified_claim_ids)} verified claim(s) address "
                            "this question; see the dossier findings"
                        ),
                        "evidence_ids": list(verification.verified_claim_ids),
                    }
                )
            )
        else:
            updated.append(question)
            still_open.append(question.question)
    return updated, still_open


def decide(
    *,
    scope: Scope,
    progress: ProgressRecord,
    history: Sequence[ProgressRecord],
    budget_exhausted: Sequence[str] = (),
    approval_missing: bool = False,
    evidence_insufficient: bool = False,
    searches_all_duplicated: bool = False,
    stage_failures: dict[str, int] | None = None,
    success_satisfied: bool = False,
    iteration: int | None = None,
    current_iteration: int | None = None,
    searched_queries: Iterable[str] = (),
    open_questions: Sequence[str] = (),
) -> IterationDecision:
    """The precedence list that ends an iteration.

    ``iteration`` is the iteration that just finished; ``current_iteration`` is how many
    iterations the session has run (they are the same when EGIR persisted the counter).
    """

    plateau = detect_plateau(history, window=scope.stop_criteria.max_consecutive_plateau)
    diminishing = detect_diminishing_returns(history)
    failures = dict(stage_failures or {})
    worst = max(failures.values()) if failures else 0
    finished = iteration if iteration is not None else progress.iteration
    ran = current_iteration if current_iteration is not None else finished

    if budget_exhausted:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.BUDGET_EXHAUSTED,
            rationale=f"per-iteration budget exhausted: {', '.join(budget_exhausted)}",
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if approval_missing:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.APPROVAL_UNAVAILABLE,
            rationale=(
                "the next step needs a named human approval that was not supplied; the design "
                "was recorded and nothing was submitted"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if evidence_insufficient:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.EVIDENCE_INSUFFICIENT,
            rationale=(
                "not enough verified evidence to answer the scope's questions, and the remaining "
                "sources in this iteration produced nothing citable"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if searches_all_duplicated:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.DUPLICATED_SEARCHES,
            rationale=(
                "every planned query had already been searched in this session; repeating them "
                "would add no evidence"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if worst >= scope.stop_criteria.stop_on_repeated_failures:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.REPEATED_FAILURES,
            rationale=(
                f"a stage failed {worst} time(s) (threshold "
                f"{scope.stop_criteria.stop_on_repeated_failures}); retrying it is not progress"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if plateau["plateau"]:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.PROGRESS_PLATEAU,
            rationale=(
                f"{plateau['consecutive_without_progress']} consecutive iteration(s) produced no "
                "new evidence, data or model improvement"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if diminishing["diminishing"]:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.DIMINISHING_RETURNS,
            rationale=(
                "the last iterations produced strictly less science per iteration; more of the "
                "same work is not the answer"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if success_satisfied:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.OBJECTIVE_SATISFIED,
            rationale="every declared success criterion is satisfied by the recorded evidence",
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    if ran >= scope.stop_criteria.max_iterations:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.MAX_ITERATIONS,
            rationale=f"iteration cap reached ({scope.stop_criteria.max_iterations})",
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )

    task, queries = next_task(
        scope, searched_queries=searched_queries, open_questions=open_questions
    )
    if task is None and not queries:
        return IterationDecision(
            verdict=IterationVerdict.STOP,
            reason=StopReason.OBJECTIVE_SATISFIED,
            rationale=(
                "no falsifiable question is left without an answer and no untried query remains"
            ),
            plateau_iterations=plateau["consecutive_without_progress"],
            failures=worst,
        )
    return IterationDecision(
        verdict=IterationVerdict.CONTINUE,
        rationale=(
            f"iteration {finished} moved the science; the next iteration targets the open "
            "question with untried queries"
        ),
        next_task=task,
        next_queries=queries,
        plateau_iterations=plateau["consecutive_without_progress"],
        failures=worst,
    )
