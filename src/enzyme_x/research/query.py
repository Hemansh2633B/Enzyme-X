"""Research-topic interpretation and search-term expansion.

The coordinator stores the original topic, expanded terms, and exact query
parameters used for every retrieval, so a research run is reproducible.
Matching a search term never establishes biological activity — evidence
classification stays with the extraction layer.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

PET_TERMS = [
    "PETase",
    "PET hydrolase",
    "polyethylene terephthalate hydrolase",
    "cutinase PET degradation",
    "enzymatic PET depolymerization",
    "MHETase",
    "PET degradation products",
]

_GENERIC_TERMS = [
    "plastic-degrading enzymes",
    "enzyme PET degradation",
    "polymer degradation enzyme",
]


def expand_research_topic(topic: str, substrates: list[str] | None = None) -> list[str]:
    """Expand a free-text research topic into deterministic search terms."""
    text = (topic or "").lower()
    terms: list[str] = []
    for term in PET_TERMS:
        if term.lower().split()[0] in text or "pet" in text:
            terms.append(term)
    if "pet" in text and not terms:
        terms.extend(PET_TERMS)
    if not terms:
        terms = [topic.strip()] if topic.strip() else []
    expanded = list(terms)
    for substrate in substrates or []:
        sub = substrate.strip()
        if sub and sub.upper() not in {t.upper() for t in expanded}:
            expanded.append(f"{sub} degrading enzyme")
    # Preserve order, drop duplicates.
    seen: set[str] = set()
    out: list[str] = []
    for term in expanded:
        key = term.lower()
        if key not in seen:
            seen.add(key)
            out.append(term)
    return out


class ResearchQuery(BaseModel):
    """A reproducible research query."""

    model_config = ConfigDict(extra="ignore")

    topic: str
    substrates: list[str] = Field(default_factory=lambda: ["PET"])
    search_terms: list[str] = Field(default_factory=list)
    max_proteins: int = 0
    max_publications_per_term: int = 10
    enrich_uniprot: bool = True
    literature: bool = True
    include_full_text: bool = False

    @classmethod
    def from_topic(
        cls,
        topic: str,
        *,
        substrates: list[str] | None = None,
        **kwargs: object,
    ) -> ResearchQuery:
        subs = substrates or ["PET"]
        return cls(
            topic=topic,
            substrates=subs,
            search_terms=expand_research_topic(topic, subs),
            **kwargs,  # type: ignore[arg-type]
        )

    def europepmc_query(self, term: str) -> str:
        return f'"{term}"' if " " not in term else term

    def parameters(self) -> dict:
        return self.model_dump()
