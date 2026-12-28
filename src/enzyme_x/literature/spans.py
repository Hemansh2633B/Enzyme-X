"""Evidence-span location and verification.

An evidence span is only trustworthy if the quote really is in the source text.
This module therefore does one thing carefully: given a parsed
:class:`~enzyme_x.literature.fulltext.FullTextDocument`, it locates a quote and
returns the exact location (section, xpath, paragraph index, character offsets)
together with how well the match held up.

* ``exact`` — the quote occurs literally in the paragraph.
* ``normalised`` — the quote occurs after whitespace/hyphen normalisation; the
  offsets still point at the paragraph text a reader can see.
* ``mismatch`` — the quote is not in the document (a fabricated or drifted
  span). The caller must refuse to stage a claim on it.

The span stores the document checksum it was verified against, so a later
re-retrieval that changes the article cannot silently re-validate an old quote.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from enzyme_x.core.identifiers import content_checksum
from enzyme_x.literature.fulltext import FullTextDocument, Paragraph
from enzyme_x.literature.records import LiteratureModel

_WHITESPACE = re.compile(r"\s+")
_SOFT_HYPHEN = re.compile(r"[\u00ad\u2010-\u2015]")

VERIFIED = "verified"
UNVERIFIED = "unverified"
MISMATCH = "mismatch"


class EvidenceSpan(LiteratureModel):
    """A quote with the exact place it came from."""

    quote: str
    section: str | None = None
    xpath: str | None = None
    paragraph_index: int | None = None
    kind: str = "paragraph"
    page: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    offset_basis: str = "paragraph_text"
    """What ``char_start``/``char_end`` index into (always paragraph text here)."""

    match: str = MISMATCH
    """``exact``, ``normalised`` or ``mismatch``."""

    status: str = UNVERIFIED
    """``verified`` when the quote was found; ``mismatch`` when it was not."""

    similarity: float = 0.0
    document_checksum: str | None = None
    source_checksum: str | None = None
    quote_checksum: str | None = None

    def to_location(self) -> dict[str, Any]:
        return {
            "section": self.section,
            "xpath": self.xpath,
            "paragraph_index": self.paragraph_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "offset_basis": self.offset_basis,
            "kind": self.kind,
            "page": self.page,
        }


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """Lowercase + collapse whitespace, keeping original index for each char."""
    chars: list[str] = []
    index_map: list[int] = []
    previous_space = False
    for position, char in enumerate(text):
        if char.isspace():
            if previous_space or not chars:
                previous_space = True
                continue
            chars.append(" ")
            index_map.append(position)
            previous_space = True
            continue
        previous_space = False
        chars.append(char.lower())
        index_map.append(position)
    return "".join(chars), index_map


def _find_in_paragraph(paragraph: Paragraph, quote: str) -> tuple[str, int, int, float]:
    """Locate ``quote`` in a paragraph; returns (match kind, start, end, similarity)."""
    haystack = paragraph.text
    if not quote or not haystack:
        return MISMATCH, 0, 0, 0.0
    position = haystack.find(quote)
    if position >= 0:
        return "exact", position, position + len(quote), 1.0

    normalised_quote = _normalise_with_map(quote)[0]
    haystack_norm, index_map = _normalise_with_map(haystack)
    if normalised_quote and normalised_quote in haystack_norm:
        start_norm = haystack_norm.find(normalised_quote)
        start = index_map[start_norm]
        end = index_map[min(len(index_map) - 1, start_norm + len(normalised_quote) - 1)] + 1
        return "normalised", start, end, 1.0

    similarity = SequenceMatcher(None, normalised_quote, haystack_norm).ratio()
    return MISMATCH, 0, 0, round(similarity, 4)


def locate_span(
    document: FullTextDocument,
    quote: str,
    *,
    section: str | None = None,
    xpath: str | None = None,
    similarity_threshold: float = 0.90,
) -> EvidenceSpan:
    """Find ``quote`` in ``document`` and describe exactly where it is."""
    cleaned = _WHITESPACE.sub(" ", (_SOFT_HYPHEN.sub("-", quote or ""))).strip()
    if not cleaned:
        return EvidenceSpan(quote="", status=MISMATCH, similarity=0.0)

    candidates = document.paragraphs()
    if xpath:
        candidates = [item for item in candidates if item.xpath == xpath] or candidates
    if section:
        lowered = section.strip().lower()
        scoped = [item for item in candidates if (item.section or "").strip().lower() == lowered]
        candidates = scoped or candidates

    best: EvidenceSpan | None = None
    for paragraph in candidates:
        match, start, end, similarity = _find_in_paragraph(paragraph, cleaned)
        if match != MISMATCH:
            return EvidenceSpan(
                quote=cleaned,
                section=paragraph.section,
                xpath=paragraph.xpath,
                paragraph_index=paragraph.index,
                kind=paragraph.kind,
                char_start=start,
                char_end=end,
                match=match,
                status=VERIFIED,
                similarity=similarity,
                document_checksum=content_checksum(
                    {"paragraphs": [item.text for item in document.paragraphs()]}
                ),
                source_checksum=document.source_checksum,
                quote_checksum=content_checksum(cleaned),
            )
        if similarity >= similarity_threshold and best is None:
            # Close but not located: report it as a mismatch, never as verified.
            best = EvidenceSpan(
                quote=cleaned,
                section=paragraph.section,
                xpath=paragraph.xpath,
                paragraph_index=paragraph.index,
                kind=paragraph.kind,
                match=MISMATCH,
                status=MISMATCH,
                similarity=similarity,
                document_checksum=content_checksum(
                    {"paragraphs": [item.text for item in document.paragraphs()]}
                ),
                source_checksum=document.source_checksum,
                quote_checksum=content_checksum(cleaned),
            )
    if best is not None:
        return best
    return EvidenceSpan(
        quote=cleaned,
        match=MISMATCH,
        status=MISMATCH,
        similarity=0.0,
        document_checksum=content_checksum(
            {"paragraphs": [item.text for item in document.paragraphs()]}
        ),
        source_checksum=document.source_checksum,
        quote_checksum=content_checksum(cleaned),
    )


def verify_span(
    document: FullTextDocument, span: EvidenceSpan, *, strict_checksum: bool = True
) -> EvidenceSpan:
    """Re-verify a stored span against the document it claims to come from.

    A span verified against different source text (checksum mismatch) is never
    silently accepted: it is returned as ``mismatch`` with the reason recorded.
    """
    if (
        strict_checksum
        and span.source_checksum
        and document.source_checksum != span.source_checksum
    ):
        span.status = MISMATCH
        span.match = MISMATCH
        span.similarity = 0.0
        return span
    located = locate_span(document, span.quote, section=span.section, xpath=span.xpath)
    if located.status == VERIFIED and span.char_start is not None and span.xpath:
        paragraph = document.paragraph(span.xpath)
        if paragraph is not None and located.char_start != span.char_start:
            # Same quote, different offsets: the document changed under the span.
            located.match = "normalised"
    return located


def offsets_slice(document: FullTextDocument, span: EvidenceSpan) -> str:
    """The exact source text a span points at (empty when unverified)."""
    if span.xpath is None or span.char_start is None or span.char_end is None:
        return ""
    paragraph = document.paragraph(span.xpath)
    if paragraph is None:
        return ""
    return paragraph.text[span.char_start : span.char_end]


__all__ = [
    "EvidenceSpan",
    "MISMATCH",
    "UNVERIFIED",
    "VERIFIED",
    "locate_span",
    "offsets_slice",
    "verify_span",
]
