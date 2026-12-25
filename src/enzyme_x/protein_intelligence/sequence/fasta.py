"""FASTA parsing (streaming-friendly, originals preserved)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
)


class FastaRecord:
    """One FASTA record: original sequence preserved verbatim."""

    def __init__(self, header: str, sequence: str) -> None:
        self.header = header.strip()
        parts = self.header.split(None, 1)
        self.identifier = parts[0] if parts else ""
        self.description = parts[1] if len(parts) > 1 else ""
        self.sequence = sequence  # original, exactly as in the file (joined lines)
        self.normalized_sequence = normalize_sequence_for_analysis(sequence)
        self.sequence_sha256 = sequence_sha256(sequence)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FastaRecord(id={self.identifier!r}, length={len(self.normalized_sequence or '')})"


def iter_fasta(lines: Iterator[str]) -> Iterator[FastaRecord]:
    header: str | None = None
    chunks: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(">"):
            if header is not None:
                yield FastaRecord(header, "".join(chunks))
            header = stripped[1:].strip()
            chunks = []
        elif stripped:
            if header is None:
                raise ValueError("FASTA sequence data encountered before any header")
            chunks.append(stripped)
    if header is not None:
        yield FastaRecord(header, "".join(chunks))


def parse_fasta(text: str) -> list[FastaRecord]:
    """Parse FASTA text into records (original sequences preserved)."""
    return list(iter_fasta(iter(text.splitlines())))


def parse_fasta_file(path: str | Path) -> Iterator[FastaRecord]:
    """Stream FASTA records from a file (gzip supported by suffix)."""
    file_path = Path(path)
    if file_path.suffix == ".gz":
        import gzip

        with gzip.open(file_path, "rt", encoding="utf-8") as handle:
            yield from iter_fasta(handle)
    else:
        with file_path.open("rt", encoding="utf-8") as handle:
            yield from iter_fasta(handle)


def write_fasta(records, path: str | Path, *, wrap: int = 60) -> dict:
    """Write FASTA records (headers + original-or-normalized sequences).

    ``records`` items may be :class:`FastaRecord` objects or mappings with
    ``identifier``/``header`` and ``sequence`` keys. Sequences are written
    as stored on the record when available; callers should normalize first
    if they want canonical output (we never silently mutate them here).
    Returns ``{"path", "record_count"}`` metadata for provenance logging.
    """
    import gzip

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    def _header_and_seq(record) -> tuple[str, str]:
        if isinstance(record, FastaRecord):
            return record.header, record.sequence
        identifier = record.get("identifier") or record.get("id") or ""
        description = record.get("description") or ""
        header = f"{identifier} {description}".strip()
        return header, str(record.get("sequence") or "")

    lines: list[str] = []
    count = 0
    for record in records:
        header, sequence = _header_and_seq(record)
        lines.append(f">{header}")
        text = "".join(sequence.split()) if not isinstance(record, FastaRecord) else sequence
        for start in range(0, len(text), wrap) if text else [0]:
            lines.append(text[start : start + wrap])
        count += 1
    content = "\n".join(lines) + ("\n" if lines else "")
    if file_path.suffix == ".gz":
        with gzip.open(file_path, "wt", encoding="utf-8") as handle:
            handle.write(content)
    else:
        file_path.write_text(content, encoding="utf-8")
    return {"path": str(file_path), "record_count": count}
