"""Deterministic publication↔protein matching.

Matches are evidence *leads*, not proof of activity. Strong matches (shared
DOI in PAZy literature references) are distinguished from textual matches
(protein name/accession mentioned in title/abstract), and the match reason
is recorded with every link.
"""

from __future__ import annotations

from dataclasses import dataclass

from enzyme_x.core.schemas import ProteinRecord, PublicationRecord


@dataclass(frozen=True)
class PublicationMatch:
    publication: PublicationRecord
    protein_source_id: str | None
    protein_uniprot_accession: str | None
    reason: str
    strength: str  # "strong" | "textual"


def _protein_identifiers(protein: ProteinRecord) -> list[str]:
    identifiers: list[str] = []
    for value in [protein.name, protein.uniprot_accession, protein.source_id]:
        if value:
            identifiers.append(str(value))
    identifiers.extend(str(s) for s in protein.synonyms if s)
    identifiers.extend(str(a) for a in protein.accessions if a)
    # De-duplicate, keep order.
    seen: set[str] = set()
    out: list[str] = []
    for item in identifiers:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def match_publication_to_proteins(
    publication: PublicationRecord, proteins: list[ProteinRecord]
) -> list[PublicationMatch]:
    matches: list[PublicationMatch] = []
    pub_doi = (publication.doi or "").lower()
    haystack = " ".join(
        part for part in [publication.title or "", publication.abstract or ""] if part
    ).lower()

    for protein in proteins:
        # Strong: PAZy literature DOI equals the publication DOI.
        protein_dois = {
            (pub.doi or "").lower() for pub in protein.publications if getattr(pub, "doi", None)
        }
        for assoc in protein.substrates or []:
            protein_dois.update(d.lower() for d in assoc.supporting_publication_dois)
        if pub_doi and pub_doi in protein_dois:
            matches.append(
                PublicationMatch(
                    publication=publication,
                    protein_source_id=protein.source_id,
                    protein_uniprot_accession=protein.uniprot_accession,
                    reason=f"shared DOI {pub_doi} in PAZy literature references",
                    strength="strong",
                )
            )
            continue
        # Textual: identifier mentioned in title/abstract.
        for identifier in _protein_identifiers(protein):
            if len(identifier) >= 4 and identifier.lower() in haystack:
                matches.append(
                    PublicationMatch(
                        publication=publication,
                        protein_source_id=protein.source_id,
                        protein_uniprot_accession=protein.uniprot_accession,
                        reason=f"identifier {identifier!r} mentioned in title/abstract",
                        strength="textual",
                    )
                )
                break
    return matches


def match_publications_to_proteins(
    publications: list[PublicationRecord], proteins: list[ProteinRecord]
) -> list[PublicationMatch]:
    matches: list[PublicationMatch] = []
    for publication in publications:
        matches.extend(match_publication_to_proteins(publication, proteins))
    return matches
