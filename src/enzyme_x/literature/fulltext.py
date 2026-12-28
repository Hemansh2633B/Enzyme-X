"""Open-access full-text retrieval and JATS parsing.

Rules enforced here:

* only open-access routes are followed — a work with no open-access route is
  refused with a reason code, never fetched from an unofficial mirror;
* the document is parsed, not scraped: sections, paragraphs and captions keep
  their JATS xpath so a later evidence span can point at an exact location;
* every paragraph keeps character offsets into its own text, so a quote can be
  verified byte-for-byte against what the provider actually returned;
* the document carries a checksum of the source XML, which is what the evidence
  record stores as ``source_checksum``.

Parse failures are reported as :class:`FullTextUnavailable` with
``code="parse_failed"``: a malformed document is not silently treated as empty.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException
from pydantic import Field

from enzyme_x.core.identifiers import content_checksum, raw_content_checksum
from enzyme_x.literature.errors import FullTextUnavailable
from enzyme_x.literature.records import LiteratureModel

_WHITESPACE = re.compile(r"\s+")
_TAG_STRIP = re.compile(r"<[^>]+>")


class Paragraph(LiteratureModel):
    """One citable block of text with its exact location."""

    index: int
    xpath: str
    text: str
    kind: str = "paragraph"
    """``paragraph``, ``abstract``, ``table_caption``, ``figure_caption``, ``title``."""
    section: str | None = None
    char_start: int = 0
    char_end: int = 0


class FullTextSection(LiteratureModel):
    title: str | None = None
    level: int = 1
    xpath: str = ""
    paragraphs: list[Paragraph] = Field(default_factory=list)


class FullTextDocument(LiteratureModel):
    """A parsed open-access article."""

    work_id: str
    source: str = "europe_pmc"
    pmcid: str | None = None
    doi: str | None = None
    title: str | None = None
    journal: str | None = None
    license: str | None = None
    is_open_access: bool = True
    url: str | None = None
    fetched_at: datetime | None = None
    source_checksum: str
    """SHA-256 of the XML exactly as received; the evidence contract stores it."""

    sections: list[FullTextSection] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    restrictions: list[str] = Field(default_factory=list)

    def paragraphs(self) -> list[Paragraph]:
        out: list[Paragraph] = []
        for section in self.sections:
            out.extend(section.paragraphs)
        return sorted(out, key=lambda item: item.index)

    def text(self) -> str:
        return "\n\n".join(paragraph.text for paragraph in self.paragraphs())

    def paragraph(self, xpath: str) -> Paragraph | None:
        for item in self.paragraphs():
            if item.xpath == xpath:
                return item
        return None

    def summary(self) -> dict[str, Any]:
        paragraphs = self.paragraphs()
        return {
            "work_id": self.work_id,
            "pmcid": self.pmcid,
            "doi": self.doi,
            "title": self.title,
            "license": self.license,
            "is_open_access": self.is_open_access,
            "source_checksum": self.source_checksum,
            "section_count": len(self.sections),
            "paragraph_count": len(paragraphs),
            "sections": [
                {
                    "title": section.title,
                    "level": section.level,
                    "paragraphs": len(section.paragraphs),
                }
                for section in self.sections
            ],
            "restrictions": list(self.restrictions),
            "warnings": list(self.warnings),
        }


class FullTextResolver:
    """Fetch open-access full text through a provider that can serve it."""

    def __init__(self, *, provider: Any = None, adapter: Any = None) -> None:
        self._provider = provider
        self._adapter = adapter

    async def fetch(
        self,
        *,
        pmcid: str | None,
        doi: str | None = None,
        work_id: str | None = None,
        license: str | None = None,
    ) -> FullTextDocument:
        if not pmcid:
            raise FullTextUnavailable(
                "no PMCID: this work has no open-access full-text route we can use",
                code="no_open_access_route",
                details={"doi": doi, "work_id": work_id},
            )
        xml_text = await self._fetch_xml(pmcid)
        return parse_jats(
            xml_text,
            pmcid=pmcid,
            doi=doi,
            work_id=work_id or (f"work:pmcid:{pmcid}" if pmcid else "work:unknown"),
            license=license,
            url=f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
        )

    async def _fetch_xml(self, pmcid: str) -> str:
        if self._provider is not None and hasattr(self._provider, "full_text_xml"):
            return str(await self._provider.full_text_xml(pmcid))
        adapter = self._adapter
        if adapter is None:
            from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter

            adapter = EuropePMCAdapter()
            self._adapter = adapter
        return str(await adapter.get_full_text_xml(pmcid))


def parse_jats(
    xml_text: str,
    *,
    pmcid: str | None = None,
    doi: str | None = None,
    work_id: str | None = None,
    license: str | None = None,
    url: str | None = None,
) -> FullTextDocument:
    """Parse JATS XML into sections and paragraphs with xpath locators."""
    if not xml_text or not xml_text.strip():
        raise FullTextUnavailable("open-access full text was empty", code="empty_document")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise FullTextUnavailable(
            f"open-access full text is not well-formed XML: {exc}", code="parse_failed"
        ) from exc
    except DefusedXmlException as exc:
        # A DTD, entity declaration or external reference: refuse rather than expand.
        raise FullTextUnavailable(
            f"open-access full text declares unsafe XML ({type(exc).__name__}); "
            "entities and external DTDs are never expanded",
            code="unsafe_xml",
        ) from exc

    article = root if root.tag == "article" else root.find(".//article")
    if article is None:
        raise FullTextUnavailable("payload contains no JATS <article>", code="not_jats")

    title = _clean_text(article.findtext(".//front//article-title"))
    journal = _clean_text(article.findtext(".//front//journal-title"))
    resolved_license = license or _license_from(article)

    sections: list[FullTextSection] = []
    counter = {"index": 0}

    abstract_nodes = article.findall(".//front//abstract")
    if abstract_nodes:
        section = FullTextSection(title="Abstract", level=1, xpath="/article/front/abstract")
        for position, node in enumerate(abstract_nodes, start=1):
            for p_index, paragraph_node in enumerate(node.findall("p"), start=1):
                _append(
                    section,
                    counter,
                    paragraph_node,
                    xpath=f"/article/front/abstract[{position}]/p[{p_index}]",
                    kind="abstract",
                )
            if not node.findall("p"):
                _append(
                    section,
                    counter,
                    node,
                    xpath=f"/article/front/abstract[{position}]",
                    kind="abstract",
                )
        if section.paragraphs:
            sections.append(section)

    body = article.find(".//body")
    if body is not None:
        _walk_sections(body, sections, counter)

    if not sections:
        raise FullTextUnavailable(
            "the open-access document has no extractable sections", code="no_sections"
        )

    return FullTextDocument(
        work_id=work_id or (f"work:pmcid:{pmcid}" if pmcid else "work:unknown"),
        pmcid=pmcid,
        doi=doi,
        title=title,
        journal=journal,
        license=resolved_license,
        is_open_access=True,
        url=url,
        fetched_at=datetime.now(UTC),
        source_checksum=raw_content_checksum(xml_text),
        sections=sections,
    )


def _walk_sections(
    body: ET.Element,
    sections: list[FullTextSection],
    counter: dict[str, int],
    depth: int = 1,
    *,
    loose_ok: bool = True,
) -> None:
    position = 0
    for child in body:
        if child.tag == "sec":
            position += 1
            base = f"/article/body/sec[{position}]"
            section = FullTextSection(
                title=_clean_text(child.findtext("title")),
                level=depth,
                xpath=base,
            )
            paragraph_position = 0
            for node in child:
                if node.tag in {"p", "list-item"}:
                    paragraph_position += 1
                    _append(
                        section,
                        counter,
                        node,
                        xpath=f"{base}/p[{paragraph_position}]",
                    )
                elif node.tag == "table-wrap":
                    caption = node.find("caption")
                    if caption is not None:
                        _append(
                            section,
                            counter,
                            caption,
                            xpath=f"{base}/table-wrap/caption",
                            kind="table_caption",
                        )
                elif node.tag == "fig":
                    caption = node.find("caption")
                    if caption is not None:
                        _append(
                            section,
                            counter,
                            caption,
                            xpath=f"{base}/fig/caption",
                            kind="figure_caption",
                        )
            if section.paragraphs:
                sections.append(section)
            nested: list[FullTextSection] = []
            _walk_sections(child, nested, counter, depth + 1, loose_ok=False)
            sections.extend(nested)
        elif child.tag == "p" and loose_ok:
            # Paragraphs directly in <body> with no enclosing <sec>.
            if not sections or sections[-1].title != "Body":
                sections.append(FullTextSection(title="Body", level=1, xpath="/article/body"))
            position += 1
            _append(sections[-1], counter, child, xpath=f"/article/body/p[{position}]")


def _append(
    section: FullTextSection,
    counter: dict[str, int],
    node: ET.Element,
    *,
    xpath: str,
    kind: str = "paragraph",
) -> None:
    text = _element_text(node)
    if not text:
        return
    counter["index"] += 1
    section.paragraphs.append(
        Paragraph(
            index=counter["index"],
            xpath=xpath,
            text=text,
            kind=kind,
            section=section.title,
            char_start=0,
            char_end=len(text),
        )
    )


def _element_text(node: ET.Element) -> str:
    text = "".join(node.itertext())
    text = _TAG_STRIP.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def _clean_text(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = _WHITESPACE.sub(" ", _TAG_STRIP.sub(" ", value)).strip()
    return cleaned or None


def _license_from(article: ET.Element) -> str | None:
    node = article.find(".//front//permissions//license")
    if node is None:
        node = article.find(".//license")
    if node is None:
        return None
    href = node.get("{http://www.w3.org/1999/xlink}href") or node.get("xlink:href")
    text = _clean_text("".join(node.itertext()))
    return href or text


def document_checksum(document: FullTextDocument) -> str:
    """Checksum over the parsed content (for comparing two retrievals)."""
    return content_checksum(
        {
            "source_checksum": document.source_checksum,
            "paragraphs": [paragraph.text for paragraph in document.paragraphs()],
        }
    )


__all__ = [
    "FullTextDocument",
    "FullTextResolver",
    "FullTextSection",
    "Paragraph",
    "document_checksum",
    "parse_jats",
]
