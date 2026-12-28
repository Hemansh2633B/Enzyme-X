"""Fielded query planning for federated literature search.

One query string is planned once and then rendered per provider in that
provider's own syntax — no provider sees the raw user string, and no provider is
trusted to interpret a field it does not have. Fields a provider cannot express
are reported as warnings instead of being dropped silently.

Example::

    title:"PET hydrolase" author:Tournier year:2020 enzyme:PETase substrate:PET

becomes a planned query with ``title``, ``author``, ``year``, ``enzyme`` and
``substrate`` fields. ``enzyme``/``substrate`` are Enzyme-X domain fields: no
bibliographic provider has them, so they are expanded into literature terms and
the resulting degradation is reported.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import Field

from enzyme_x.literature.records import LiteratureModel

# -- field vocabulary --------------------------------------------------------

FIELD_ALIASES: dict[str, str] = {
    "ti": "title",
    "title": "title",
    "ab": "abstract",
    "abstract": "abstract",
    "au": "author",
    "author": "author",
    "authors": "author",
    "jr": "journal",
    "journal": "journal",
    "ta": "journal",
    "yr": "year",
    "year": "year",
    "date": "year",
    "doi": "doi",
    "pmid": "pmid",
    "pmcid": "pmcid",
    "enzyme": "enzyme",
    "protein": "enzyme",
    "uniprot": "enzyme",
    "substrate": "substrate",
    "material": "substrate",
    "endpoint": "endpoint",
    "keyword": "text",
    "all": "text",
}

BIBLIOGRAPHIC_FIELDS = frozenset({"title", "abstract", "author", "journal", "year", "doi", "pmid"})
DOMAIN_FIELDS = frozenset({"enzyme", "substrate", "endpoint"})
"""Enzyme-X domain fields. No bibliographic provider indexes these directly."""

DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "PETase": ("PETase", "PET hydrolase", "polyethylene terephthalate hydrolase"),
    "PET": ("PET", "polyethylene terephthalate"),
    "MHETase": ("MHETase",),
    "cutinase": ("cutinase",),
    "PET hydrolase": ("PET hydrolase", "PETase"),
}

SUPPORTED_FIELDS: dict[str, frozenset[str]] = {
    "europe_pmc": frozenset(
        {"title", "abstract", "author", "journal", "year", "doi", "pmid", "text", "enzyme"}
    ),
    "pubmed": frozenset(
        {"title", "abstract", "author", "journal", "year", "doi", "pmid", "text", "enzyme"}
    ),
    "crossref": frozenset({"title", "author", "journal", "year", "doi", "text"}),
    "openalex": frozenset({"title", "abstract", "author", "year", "doi", "text"}),
    "semantic_scholar": frozenset({"title", "abstract", "author", "year", "doi", "text"}),
}

_FIELD_RE = re.compile(r"\b([A-Za-z_]{2,12}):(\"[^\"]*\"|\S+)")
_TERM_SPLIT = re.compile(r"[\s,;]+")


class QueryPlanError(ValueError):
    """The query could not be planned (empty, or an unusable field value)."""


class PlannedQuery(LiteratureModel):
    """A parsed, provider-agnostic query."""

    raw: str
    fields: dict[str, list[str]] = Field(default_factory=dict)
    free_text: str = ""
    unknown_fields: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    # -- terms ---------------------------------------------------------------
    def values(self, name: str) -> list[str]:
        values: list[str] = self.fields.get(name) or []
        return list(values) if isinstance(values, list) else [str(values)]

    def first(self, name: str) -> str | None:
        items = self.values(name)
        return items[0] if items else None

    def domain_terms(self) -> list[str]:
        """Expand domain fields into terms a bibliographic index can match."""
        terms: list[str] = []
        for name in DOMAIN_FIELDS:
            for value in self.values(name):
                terms.extend(DOMAIN_TERMS.get(value, (value,)))
        return _dedupe(terms)

    def search_terms(self) -> list[str]:
        """Every term worth scoring a returned work against."""
        terms: list[str] = []
        terms.extend(self.values("title"))
        terms.extend(self.values("abstract"))
        terms.extend(self.domain_terms())
        terms.extend(_TERM_SPLIT.split(self.free_text))
        return [term for term in _dedupe(terms) if len(term) > 1]

    def is_empty(self) -> bool:
        return not self.fields and not self.free_text.strip()

    # -- rendering -----------------------------------------------------------
    def to_europepmc(self) -> str:
        parts: list[str] = []
        mapping = {
            "title": "TITLE",
            "abstract": "ABSTRACT",
            "author": "AUTH",
            "journal": "JOURNAL",
            "year": "PUB_YEAR",
            "doi": "DOI",
            "pmid": "EXT_ID",
        }
        for name, prefix in mapping.items():
            for value in self.values(name):
                parts.append(f'{prefix}:"{_clean(value)}"')
        for term in self.domain_terms():
            parts.append(f'"{_clean(term)}"')
        if self.free_text.strip():
            parts.append(f"({self.free_text.strip()})")
        return " AND ".join(parts) if parts else "*"

    def to_pubmed(self) -> str:
        parts: list[str] = []
        mapping = {
            "title": "ti",
            "abstract": "ab",
            "author": "au",
            "journal": "ta",
            "year": "dp",
            "doi": "doi",
            "pmid": "pmid",
        }
        for name, tag in mapping.items():
            for value in self.values(name):
                parts.append(f"{_clean(value)}[{tag}]")
        for term in self.domain_terms():
            parts.append(f"{_clean(term)}[tiab]")
        if self.free_text.strip():
            parts.append(f"({self.free_text.strip()})")
        return " AND ".join(parts) if parts else ""

    def to_crossref_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"rows": 20}
        bibliographic = [*self.values("title"), *self.domain_terms(), self.free_text.strip()]
        query_text = " ".join(item for item in bibliographic if item)
        if query_text:
            params["query.bibliographic"] = query_text
        elif self.values("doi"):
            params["query.bibliographic"] = self.values("doi")[0]
        authors = self.values("author")
        if authors:
            params["query.author"] = " ".join(authors)
        journals = self.values("journal")
        if journals:
            params["query.container-title"] = journals[0]
        filters: list[str] = []
        for year in self.values("year"):
            years = _expand_year(year)
            if years:
                filters.append(f"from-pub-date:{years[0]}-01-01")
                filters.append(f"until-pub-date:{years[-1]}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        return params

    def to_openalex_params(self) -> dict[str, Any]:
        filters: list[str] = []
        search_parts: list[str] = []
        for title in self.values("title"):
            filters.append(f"title.search:{_clean(title)}")
        for doi in self.values("doi"):
            filters.append(f"doi:{doi}")
        for year in self.values("year"):
            if year.isdigit():
                filters.append(f"publication_year:{year}")
        search_parts.extend(self.domain_terms())
        if self.free_text.strip():
            search_parts.append(self.free_text.strip())
        search_parts.extend(self.values("abstract"))
        params: dict[str, Any] = {"per-page": 20}
        if search_parts:
            params["search"] = " ".join(search_parts)
        if filters:
            params["filter"] = ",".join(filters)
        authors = self.values("author")
        if authors:
            params["search"] = " ".join([*search_parts, *authors]).strip()
        return params

    def unsupported_fields(self, provider: str) -> list[str]:
        """Fields this query uses that ``provider`` cannot express."""
        supported = SUPPORTED_FIELDS.get(provider)
        if supported is None:
            return []
        used = set(self.fields)
        if self.unknown_fields:
            used.update(self.unknown_fields)
        missing = sorted(name for name in used if name not in supported)
        if provider not in {"europe_pmc", "pubmed"} and DOMAIN_FIELDS & used:
            # Domain fields are expanded to text for providers without them.
            missing = [name for name in missing if name not in DOMAIN_FIELDS]
        return missing

    def explain(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "fields": {name: list(values) for name, values in self.fields.items()},
            "free_text": self.free_text,
            "domain_terms": self.domain_terms(),
            "search_terms": self.search_terms(),
            "unknown_fields": list(self.unknown_fields),
            "notes": list(self.notes),
            "rendered": {
                provider: {
                    "unsupported_fields": self.unsupported_fields(provider),
                }
                for provider in SUPPORTED_FIELDS
            },
        }


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(value.strip())
    return out


def _clean(value: str) -> str:
    """Strip characters that would break a provider's query grammar."""
    return re.sub(r'["\\]', "", str(value)).strip()


def _expand_year(value: str) -> list[str]:
    match = re.fullmatch(r"(\d{4})(?:\s*-\s*(\d{4}))?", value.strip())
    if not match:
        return []
    start = match.group(1)
    end = match.group(2) or start
    return [start, end]


def plan_query(raw: str) -> PlannedQuery:
    """Parse a fielded query string into a :class:`PlannedQuery`."""
    text = (raw or "").strip()
    if not text:
        raise QueryPlanError("query is empty")

    fields: dict[str, list[str]] = {}
    unknown: list[str] = []
    notes: list[str] = []

    def _consume(match: re.Match[str]) -> str:
        name = match.group(1).lower()
        value = match.group(2)
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1]
        value = value.strip()
        canonical = FIELD_ALIASES.get(name)
        if canonical is None:
            unknown.append(name)
            notes.append(f"unknown field {name!r} was treated as free text")
            return f"{name}:{value}"
        if not value:
            return ""
        fields.setdefault(canonical, []).append(value)
        return " "

    free_text = _FIELD_RE.sub(_consume, text).strip()
    free_text = re.sub(r"\s+", " ", free_text).strip()

    if not fields and not free_text:
        raise QueryPlanError("query has no searchable content")

    for name in DOMAIN_FIELDS:
        if fields.get(name):
            notes.append(
                f"field {name!r} has no bibliographic index; it was expanded to "
                "literature terms and every provider saw it as text"
            )
    return PlannedQuery(
        raw=text, fields=fields, free_text=free_text, unknown_fields=unknown, notes=notes
    )


__all__ = [
    "BIBLIOGRAPHIC_FIELDS",
    "DOMAIN_FIELDS",
    "DOMAIN_TERMS",
    "PlannedQuery",
    "QueryPlanError",
    "SUPPORTED_FIELDS",
    "plan_query",
]
