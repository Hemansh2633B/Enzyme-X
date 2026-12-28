"""Explainable relevance ranking for literature results.

Every score is a weighted sum of named, bounded components, and every component
carries the reason it scored what it scored. A caller can therefore answer "why
is this paper third?" without asking a model.

Optional model reranking exists but is advisory: it is off unless explicitly
configured, it can only reorder results (never drop them), it is recorded
alongside the deterministic score, and its failure leaves the deterministic
order untouched.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from enzyme_x.literature.records import LiteratureModel, LiteratureWork

# Component weights. They sum to 1.0; the retraction penalty is applied after.
WEIGHTS: dict[str, float] = {
    "title_match": 0.30,
    "abstract_match": 0.15,
    "recency": 0.15,
    "citation_impact": 0.15,
    "provider_agreement": 0.10,
    "review_status": 0.10,
    "metadata_completeness": 0.05,
}

RETRACTION_PENALTY = 0.60
CONCERN_PENALTY = 0.20
RECENCY_HALF_LIFE_YEARS = 6.0
CITATION_SATURATION = 1000.0


class ScoreComponent(LiteratureModel):
    name: str
    weight: float
    raw: float = Field(ge=0.0, le=1.0)
    contribution: float
    explanation: str


class RankedWork(LiteratureModel):
    work: LiteratureWork
    score: float
    components: list[ScoreComponent] = Field(default_factory=list)
    penalties: list[ScoreComponent] = Field(default_factory=list)
    model_score: float | None = None
    model_applied: bool = False
    warnings: list[str] = Field(default_factory=list)

    def explain(self, *, rank: int | None = None) -> dict[str, Any]:
        payload = self.work.to_summary()
        payload.update(
            {
                "rank": rank,
                "score": round(self.score, 6),
                "components": [
                    {
                        "name": component.name,
                        "weight": component.weight,
                        "raw": round(component.raw, 4),
                        "contribution": round(component.contribution, 4),
                        "why": component.explanation,
                    }
                    for component in self.components
                ],
                "penalties": [
                    {
                        "name": component.name,
                        "contribution": round(component.contribution, 4),
                        "why": component.explanation,
                    }
                    for component in self.penalties
                ],
                "model_score": self.model_score,
                "model_applied": self.model_applied,
                "warnings": list(self.warnings),
            }
        )
        return payload


@runtime_checkable
class Reranker(Protocol):
    """Advisory model reranker: work ids or titles in, 0..1 relevance out."""

    name: str

    def __call__(self, query: str, works: Sequence[LiteratureWork]) -> Mapping[str, float]: ...


RerankerFn = Callable[[str, Sequence[LiteratureWork]], Mapping[str, float]]


def _term_coverage(text: str | None, terms: Sequence[str]) -> tuple[float, list[str]]:
    if not text or not terms:
        return 0.0, []
    haystack = text.lower()
    hits = [term for term in terms if term and term.lower() in haystack]
    unique_terms = {term.lower() for term in terms if term}
    if not unique_terms:
        return 0.0, []
    matched = {term.lower() for term in hits}
    return len(matched) / len(unique_terms), hits


def _recency_raw(year: int | None, now_year: int) -> float:
    if not year:
        return 0.35
    age = max(0, now_year - int(year))
    return float(0.5 ** (age / RECENCY_HALF_LIFE_YEARS))


def _citation_raw(count: int | None) -> float:
    if count is None:
        return 0.0
    if count <= 0:
        return 0.0
    return min(1.0, math.log1p(count) / math.log1p(CITATION_SATURATION))


def _provider_raw(work: LiteratureWork) -> float:
    # Two independent providers is treated as full agreement; more is no better.
    return min(1.0, len({hit.provider for hit in work.hits}) / 2.0)


def _review_raw(work: LiteratureWork) -> tuple[float, str]:
    if work.is_retracted:
        return 0.1, "retracted record"
    if work.peer_reviewed:
        return 1.0, "peer-reviewed record from at least one provider"
    if work.is_preprint:
        return 0.55, "preprint: not peer reviewed"
    return 0.3, "no peer-review state reported"


def _completeness_raw(work: LiteratureWork) -> tuple[float, str]:
    checks = {
        "title": bool(work.title),
        "abstract": bool(work.abstract),
        "authors": bool(work.authors),
        "year": bool(work.year),
        "journal": bool(work.journal),
        "identifiers": bool(
            work.identifiers.doi or work.identifiers.pmid or work.identifiers.pmcid
        ),
    }
    present = sum(1 for value in checks.values() if value)
    missing = [name for name, value in checks.items() if not value]
    explanation = "all core fields present" if not missing else "missing: " + ", ".join(missing)
    return present / len(checks), explanation


def score_work(
    work: LiteratureWork,
    *,
    terms: Sequence[str],
    now: datetime | None = None,
) -> RankedWork:
    """Score one work deterministically, with a component breakdown."""
    current = now or datetime.now(UTC)
    components: list[ScoreComponent] = []

    title_raw, title_hits = _term_coverage(work.title, terms)
    components.append(
        ScoreComponent(
            name="title_match",
            weight=WEIGHTS["title_match"],
            raw=title_raw,
            contribution=title_raw * WEIGHTS["title_match"],
            explanation=(
                f"matched {len(title_hits)}/{len({t.lower() for t in terms})} query terms in title"
                if terms
                else "no query terms to match"
            ),
        )
    )

    abstract_raw, abstract_hits = _term_coverage(work.abstract, terms)
    components.append(
        ScoreComponent(
            name="abstract_match",
            weight=WEIGHTS["abstract_match"],
            raw=abstract_raw,
            contribution=abstract_raw * WEIGHTS["abstract_match"],
            explanation=(
                f"matched {len(abstract_hits)} query terms in abstract"
                if work.abstract
                else "no abstract available"
            ),
        )
    )

    recency_raw = _recency_raw(work.year, current.year)
    components.append(
        ScoreComponent(
            name="recency",
            weight=WEIGHTS["recency"],
            raw=recency_raw,
            contribution=recency_raw * WEIGHTS["recency"],
            explanation=(
                f"published {work.year} (half-life {RECENCY_HALF_LIFE_YEARS:g} years)"
                if work.year
                else "publication year unknown (neutral score)"
            ),
        )
    )

    citation_raw = _citation_raw(work.citation_count)
    components.append(
        ScoreComponent(
            name="citation_impact",
            weight=WEIGHTS["citation_impact"],
            raw=citation_raw,
            contribution=citation_raw * WEIGHTS["citation_impact"],
            explanation=(
                f"{work.citation_count} citations (log-scaled, saturates at "
                f"{CITATION_SATURATION:g})"
                if work.citation_count is not None
                else "no citation count from any provider"
            ),
        )
    )

    provider_raw = _provider_raw(work)
    components.append(
        ScoreComponent(
            name="provider_agreement",
            weight=WEIGHTS["provider_agreement"],
            raw=provider_raw,
            contribution=provider_raw * WEIGHTS["provider_agreement"],
            explanation=f"reported by {', '.join(work.providers) or 'no provider'}",
        )
    )

    review_raw, review_reason = _review_raw(work)
    components.append(
        ScoreComponent(
            name="review_status",
            weight=WEIGHTS["review_status"],
            raw=review_raw,
            contribution=review_raw * WEIGHTS["review_status"],
            explanation=review_reason,
        )
    )

    completeness_raw, completeness_reason = _completeness_raw(work)
    components.append(
        ScoreComponent(
            name="metadata_completeness",
            weight=WEIGHTS["metadata_completeness"],
            raw=completeness_raw,
            contribution=completeness_raw * WEIGHTS["metadata_completeness"],
            explanation=completeness_reason,
        )
    )

    penalties: list[ScoreComponent] = []
    if work.is_retracted:
        penalties.append(
            ScoreComponent(
                name="retraction",
                weight=RETRACTION_PENALTY,
                raw=1.0,
                contribution=-RETRACTION_PENALTY,
                explanation="work is retracted; it may be cited as retracted evidence only",
            )
        )
    if work.has_concern:
        penalties.append(
            ScoreComponent(
                name="correction_or_concern",
                weight=CONCERN_PENALTY,
                raw=1.0,
                contribution=-CONCERN_PENALTY,
                explanation="correction or expression of concern exists; check versions",
            )
        )

    total = sum(component.contribution for component in components) + sum(
        component.contribution for component in penalties
    )
    warnings: list[str] = []
    if work.is_retracted:
        warnings.append("retracted work: do not present as valid evidence")
    if work.conflicts:
        warnings.append(
            "metadata conflicts: " + ", ".join(sorted({item.field for item in work.conflicts}))
        )
    return RankedWork(
        work=work,
        score=max(0.0, round(total, 6)),
        components=components,
        penalties=penalties,
        warnings=warnings,
    )


def rank_works(
    works: Sequence[LiteratureWork],
    *,
    terms: Sequence[str],
    query: str = "",
    now: datetime | None = None,
    reranker: RerankerFn | None = None,
    rerank_weight: float = 0.25,
) -> list[RankedWork]:
    """Rank works deterministically, then optionally blend an advisory model score."""
    ranked = [score_work(work, terms=terms, now=now) for work in works]
    warnings: list[str] = []

    if reranker is not None and ranked:
        try:
            model_scores = reranker(query, [item.work for item in ranked])
        except Exception as exc:  # noqa: BLE001 - a reranker must never break search
            warnings.append(f"model reranker {getattr(reranker, 'name', 'model')} failed: {exc}")
            model_scores = {}
        for item in ranked:
            value = model_scores.get(item.work.work_id)
            if value is None:
                value = model_scores.get(item.work.title or "")
            if value is None:
                item.warnings.append("reranker returned no score for this work")
                continue
            item.model_score = max(0.0, min(1.0, float(value)))
            item.model_applied = True
            item.score = round(
                (1 - rerank_weight) * item.score + rerank_weight * item.model_score, 6
            )
    elif reranker is None:
        warnings.append("deterministic ranking only; no model reranker is configured")

    ordered = sorted(
        ranked,
        key=lambda item: (-item.score, item.work.year or 0, item.work.work_id),
    )
    for item in ordered:
        for warning in warnings:
            if warning not in item.warnings:
                item.warnings.append(warning)
    return ordered


def summarise_weights() -> dict[str, float]:
    """The weighting scheme, for docs and tool output."""
    return {
        **WEIGHTS,
        "retraction_penalty": -RETRACTION_PENALTY,
        "correction_penalty": -CONCERN_PENALTY,
    }


__all__ = [
    "CONCERN_PENALTY",
    "RankedWork",
    "Reranker",
    "RerankerFn",
    "RETRACTION_PENALTY",
    "ScoreComponent",
    "WEIGHTS",
    "rank_works",
    "score_work",
    "summarise_weights",
]
