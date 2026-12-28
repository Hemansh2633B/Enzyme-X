"""Deterministic deduplication and field merging across providers.

The same paper arrives from Crossref, OpenAlex, PubMed and Europe PMC as four
records with four ids that do not always overlap. This module clusters them:

1. **Identifier union** — DOI, PMID, PMCID and OpenAlex id are joined first; an
   identifier match is authoritative.
2. **Bibliographic similarity** — a normalised title plus a compatible year and a
   shared author surname joins records that carry no shared identifier. Short or
   generic titles are never used as keys on their own.
3. **Field merge** — each field is taken from a documented provider precedence
   order (Crossref for bibliographic metadata, PubMed/Europe PMC for
   identifiers and abstracts, OpenAlex for citation counts) and the provider
   that supplied each field is recorded in ``merged_fields``.
4. **Conflict detection** — when providers disagree on title, year, journal or
   first author after normalisation, the disagreement is kept as a
   :class:`MetadataConflict` with a severity instead of being silently resolved.

Nothing here guesses. A work with no identifiers and no safe title key stays in
its own cluster with ``limitations`` saying why it could not be merged.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from enzyme_x.core.identifiers import content_checksum
from enzyme_x.literature.records import (
    FullTextRoute,
    LiteratureWork,
    MetadataConflict,
    ProviderHit,
    WorkDates,
    WorkIdentifiers,
    WorkState,
)

# Field → provider precedence. First provider that has a value wins.
FIELD_PRECEDENCE: dict[str, tuple[str, ...]] = {
    "title": ("crossref", "pubmed", "europe_pmc", "openalex", "semantic_scholar"),
    "abstract": ("pubmed", "europe_pmc", "crossref", "openalex", "semantic_scholar"),
    "authors": ("crossref", "pubmed", "europe_pmc", "openalex", "semantic_scholar"),
    "journal": ("crossref", "pubmed", "europe_pmc", "openalex", "semantic_scholar"),
    "year": ("crossref", "pubmed", "europe_pmc", "openalex", "semantic_scholar"),
    "citation_count": ("openalex", "semantic_scholar", "europe_pmc", "crossref"),
    "license": ("unpaywall", "europe_pmc", "openalex", "crossref"),
}

PROVIDER_ORDER: tuple[str, ...] = (
    "crossref",
    "pubmed",
    "europe_pmc",
    "openalex",
    "unpaywall",
    "semantic_scholar",
    "pazy",
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)

_TITLE_NOISE = re.compile(r"[^a-z0-9 ]+")
_PREPRINT_SUFFIX = re.compile(r"\b(preprint|posted content|accepted manuscript)\b", re.IGNORECASE)


def normalise_title(title: str | None) -> str:
    """Lowercase, de-punctuate and collapse a title for comparison."""
    if not title:
        return ""
    text = unicodedata.normalize("NFKD", str(title))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = _PREPRINT_SUFFIX.sub(" ", text)
    text = _TITLE_NOISE.sub(" ", text)
    return " ".join(text.split())


def title_signature(title: str | None) -> str:
    """Content words of a title, stopwords removed (order preserved)."""
    return " ".join(word for word in normalise_title(title).split() if word not in _STOPWORDS)


def surname(author: str | None) -> str:
    """Surname from ``"Last, First"``, ``"First Last"`` or ``"Last Initials"``.

    PubMed writes ``Tournier V`` while Crossref writes ``V. Tournier``; both must
    reduce to ``tournier`` or the same paper fails to merge.
    """
    if not author:
        return ""
    text = str(author).strip()
    if "," in text:
        text = text.split(",", 1)[0]
    parts = [part for part in re.split(r"\s+", text) if part]
    if not parts:
        return ""
    last = parts[-1]
    initials = last.replace(".", "")
    # Trailing initials (``Tournier V``, ``Tournier VJ``): the surname precedes.
    if (
        len(parts) > 1
        and len(last) <= 3
        and initials.isalpha()
        and (initials.isupper() or last.endswith("."))
        and len(parts[-2]) > 2
    ):
        return parts[-2].lower()
    return last.lower()


def _first_author(hit: ProviderHit) -> str:
    return surname(hit.authors[0]) if hit.authors else ""


def _titles_match(a: str, b: str) -> bool:
    left, right = title_signature(a), title_signature(b)
    if not left or not right:
        return False
    if left == right:
        return True
    if min(len(left), len(right)) < 25:
        # Short titles compare exactly only; otherwise "PET" would merge papers.
        return False
    return SequenceMatcher(None, left, right).ratio() >= 0.92


def _years_compatible(a: int | None, b: int | None) -> bool:
    if a is None or b is None:
        return True
    return abs(int(a) - int(b)) <= 1


def _same_work(a: ProviderHit, b: ProviderHit) -> tuple[bool, str]:
    """Decide whether two hits describe the same work, with the reason."""
    shared = set(a.identifiers.identity_keys()) & set(b.identifiers.identity_keys())
    if shared:
        return True, f"shared identifier {sorted(shared)[0]}"
    if a.identifiers.doi and b.identifiers.doi and a.identifiers.doi == b.identifiers.doi:
        return True, "shared DOI"
    if _titles_match(a.title or "", b.title or "") and _years_compatible(a.year, b.year):
        left, right = _first_author(a), _first_author(b)
        if not left or not right or left == right:
            return True, "normalised title + compatible year"
        # Same title and year but different first author is suspicious, not merged.
        return False, "title matches but first author differs"
    return False, "no shared identifier and titles do not match"


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.reasons: dict[tuple[int, int], str] = {}

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int, reason: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        self.parent[max(root_left, root_right)] = min(root_left, root_right)
        self.reasons[(min(left, right), max(left, right))] = reason


def cluster_hits(hits: list[ProviderHit]) -> list[list[ProviderHit]]:
    """Group hits into clusters of the same work (deterministic order)."""
    if not hits:
        return []
    ordered = sorted(
        hits,
        key=lambda hit: (
            PROVIDER_ORDER.index(hit.provider) if hit.provider in PROVIDER_ORDER else 99,
            hit.provider_id,
        ),
    )
    uf = _UnionFind(len(ordered))
    # Stage 1: identifiers (index-based, avoids O(n^2) id comparisons).
    by_identifier: dict[str, int] = {}
    for index, hit in enumerate(ordered):
        for key in hit.identifiers.identity_keys():
            existing = by_identifier.get(key)
            if existing is None:
                by_identifier[key] = index
            else:
                uf.union(existing, index, f"shared identifier {key}")
    # Stage 2: title/author/year similarity for everything still separate.
    for left in range(len(ordered)):
        for right in range(left + 1, len(ordered)):
            if uf.find(left) == uf.find(right):
                continue
            same, reason = _same_work(ordered[left], ordered[right])
            if same:
                uf.union(left, right, reason)
    clusters: dict[int, list[ProviderHit]] = {}
    for index, hit in enumerate(ordered):
        clusters.setdefault(uf.find(index), []).append(hit)
    return [clusters[root] for root in sorted(clusters)]


def _pick(hits: list[ProviderHit], field_name: str, getter: Any) -> tuple[Any, str | None]:
    precedence = FIELD_PRECEDENCE.get(field_name, PROVIDER_ORDER)
    for provider in precedence:
        for hit in hits:
            if hit.provider != provider:
                continue
            value = getter(hit)
            if value not in (None, "", [], {}):
                return value, provider
    for hit in hits:
        value = getter(hit)
        if value not in (None, "", [], {}):
            return value, hit.provider
    return None, None


def _merge_dates(hits: list[ProviderHit]) -> WorkDates:
    merged = WorkDates()
    for hit in hits:
        merged = merged.merge(hit.dates)
    return merged


def _merge_states(hits: list[ProviderHit]) -> list[WorkState]:
    states: list[WorkState] = []
    for hit in hits:
        for state in hit.states_or_unknown():
            if state not in states:
                states.append(state)
    # A work with any peer-reviewed record is not "just" a preprint.
    if WorkState.PEER_REVIEWED in states and WorkState.PREPRINT in states:
        states = [state for state in states if state != WorkState.UNKNOWN]
    if states == [WorkState.UNKNOWN]:
        return [WorkState.UNKNOWN]
    return [state for state in states if state != WorkState.UNKNOWN] or [WorkState.UNKNOWN]


def _detect_conflicts(hits: list[ProviderHit]) -> list[MetadataConflict]:
    conflicts: list[MetadataConflict] = []
    if len(hits) < 2:
        return conflicts

    titles = {hit.provider: hit.title for hit in hits if hit.title}
    signatures = {provider: title_signature(title) for provider, title in titles.items()}
    if len(set(signatures.values())) > 1:
        exact = len({normalise_title(title) for title in titles.values()}) == 1
        conflicts.append(
            MetadataConflict(
                field="title",
                values={provider: str(title) for provider, title in titles.items()},
                severity="low" if exact else "medium",
                resolution="precedence:crossref",
                note="providers returned different title strings" if exact else "titles differ",
            )
        )

    years = {hit.provider: hit.year for hit in hits if hit.year}
    if len(set(years.values())) > 1:
        conflicts.append(
            MetadataConflict(
                field="year",
                values={provider: str(year) for provider, year in years.items()},
                severity="medium",
                resolution="precedence:crossref",
                note="providers returned different publication years",
            )
        )

    journals = {hit.provider: hit.journal for hit in hits if hit.journal}
    normalised = {provider: normalise_title(name) for provider, name in journals.items()}
    if len(set(normalised.values())) > 1:
        conflicts.append(
            MetadataConflict(
                field="journal",
                values={provider: str(name) for provider, name in journals.items()},
                severity="low",
                resolution="precedence:crossref",
                note="journal title differs between providers",
            )
        )

    first_authors = {hit.provider: _first_author(hit) for hit in hits if hit.authors}
    if len({value for value in first_authors.values() if value}) > 1:
        conflicts.append(
            MetadataConflict(
                field="first_author",
                values={provider: value for provider, value in first_authors.items() if value},
                severity="medium",
                resolution="precedence:crossref",
                note="first-author surname differs between providers",
            )
        )

    retractions = {hit.provider: WorkState.RETRACTION in hit.states for hit in hits}
    if len(set(retractions.values())) > 1 and any(retractions.values()):
        conflicts.append(
            MetadataConflict(
                field="retraction",
                values={provider: str(flag) for provider, flag in retractions.items()},
                severity="high",
                resolution="fail_closed",
                note="one provider reports a retraction the others do not; treat as retracted",
            )
        )
    return conflicts


def build_work(hits: list[ProviderHit]) -> LiteratureWork:
    """Merge a cluster of hits into one :class:`LiteratureWork`."""
    if not hits:
        raise ValueError("cannot build a work from zero hits")
    ordered = sorted(
        hits,
        key=lambda hit: (
            PROVIDER_ORDER.index(hit.provider) if hit.provider in PROVIDER_ORDER else 99,
            hit.provider_id,
        ),
    )
    identifiers = WorkIdentifiers()
    for hit in ordered:
        identifiers = identifiers.merge(hit.identifiers)

    title, title_source = _pick(ordered, "title", lambda hit: hit.title)
    abstract, abstract_source = _pick(ordered, "abstract", lambda hit: hit.abstract)
    authors, authors_source = _pick(ordered, "authors", lambda hit: hit.authors)
    journal, journal_source = _pick(ordered, "journal", lambda hit: hit.journal)
    year, year_source = _pick(ordered, "year", lambda hit: hit.year)
    citations, citation_source = _pick(ordered, "citation_count", lambda hit: hit.citation_count)
    license_name, license_source = _pick(ordered, "license", lambda hit: hit.license)

    merged_fields: dict[str, str] = {}
    for name, source in (
        ("title", title_source),
        ("abstract", abstract_source),
        ("authors", authors_source),
        ("journal", journal_source),
        ("year", year_source),
        ("citation_count", citation_source),
        ("license", license_source),
    ):
        if source:
            merged_fields[name] = source

    states = _merge_states(ordered)
    conflicts = _detect_conflicts(ordered)
    if any(conflict.field == "retraction" for conflict in conflicts):
        states = [*[state for state in states if state != WorkState.UNKNOWN], WorkState.RETRACTION]

    routes: list[FullTextRoute] = []
    for hit in ordered:
        for route in hit.full_text_routes:
            key = (route.kind, route.url)
            if all((existing.kind, existing.url) != key for existing in routes):
                routes.append(route)

    open_access_values = [hit.is_open_access for hit in ordered if hit.is_open_access is not None]
    is_open_access = any(open_access_values) if open_access_values else None

    limitations: list[str] = []
    if not identifiers.doi and not identifiers.pmid and not identifiers.pmcid:
        limitations.append("no persistent identifier from any provider")
    if len({title_source, abstract_source} - {None}) > 1:
        limitations.append("title and abstract came from different providers")
    review_fields = sorted(
        {conflict.field for conflict in conflicts if conflict.severity in {"medium", "high"}}
    )
    if review_fields:
        limitations.append(
            "providers disagree on " + ", ".join(review_fields) + "; review before citing"
        )
    if any(conflict.severity == "high" for conflict in conflicts):
        limitations.append("at least one conflict needs a human decision")
    if states == [WorkState.UNKNOWN]:
        limitations.append("no provider reported peer-review or preprint state")

    work_id = _work_id(identifiers, title, year)
    return LiteratureWork(
        work_id=work_id,
        identifiers=identifiers,
        title=title,
        abstract=abstract,
        authors=list(authors or []),
        journal=journal,
        year=year,
        dates=_merge_dates(ordered),
        states=states,
        publication_type=_pick(ordered, "publication_type", lambda hit: hit.publication_type)[0],
        is_open_access=is_open_access,
        license=license_name,
        full_text_routes=routes,
        citation_count=citations,
        reference_count=max((hit.reference_count or 0 for hit in ordered), default=0) or None,
        hits=ordered,
        conflicts=conflicts,
        merged_fields=merged_fields,
        limitations=limitations,
    )


def _work_id(identifiers: WorkIdentifiers, title: str | None, year: int | None) -> str:
    keys = identifiers.identity_keys()
    if keys:
        return "work:" + keys[0].replace("/", "_")
    digest = content_checksum({"title": title_signature(title), "year": year})[:16]
    return f"work:title:{digest}"


def dedupe_hits(hits: list[ProviderHit]) -> list[LiteratureWork]:
    """Cluster and merge hits in one call (order: strongest identifier first)."""
    works = [build_work(cluster) for cluster in cluster_hits(hits)]
    return sorted(works, key=lambda work: work.work_id)


__all__ = [
    "FIELD_PRECEDENCE",
    "PROVIDER_ORDER",
    "build_work",
    "cluster_hits",
    "dedupe_hits",
    "normalise_title",
    "surname",
    "title_signature",
]
