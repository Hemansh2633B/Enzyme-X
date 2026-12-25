"""Identifier normalization and checksum helpers.

Scientific integrity depends on stable identifiers: DOIs, accessions, PMIDs,
sequence checksums, and content hashes must normalize deterministically so
re-ingestion is idempotent and duplicates are detectable.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any

_DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)

_PMC_RE = re.compile(r"^(?:PMC)?(\d+)$", re.IGNORECASE)
_ACCESSION_RE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)?$")


def new_id() -> str:
    """Return a new UUID4 hex-with-hyphens identifier string."""
    return str(uuid.uuid4())


def normalize_doi(doi: str | None) -> str | None:
    """Normalize a DOI: strip resolver/``doi:`` prefixes, lowercase, trim."""
    if doi is None:
        return None
    text = str(doi).strip()
    if not text:
        return None
    lowered = text.lower()
    for prefix in _DOI_PREFIXES:
        if lowered.startswith(prefix):
            text = text[len(prefix) :]
            lowered = text.lower()
            break
    text = text.strip().strip(".").lower()
    return text or None


def normalize_accession(accession: str | None) -> str | None:
    """Normalize a UniProt-style accession (uppercase, trimmed)."""
    if accession is None:
        return None
    text = str(accession).strip().upper()
    if not text:
        return None
    return text


def is_plausible_accession(accession: str | None) -> bool:
    normalized = normalize_accession(accession)
    if normalized is None:
        return False
    return bool(_ACCESSION_RE.match(normalized)) and 3 <= len(normalized) <= 15


def normalize_pmid(pmid: str | None) -> str | None:
    if pmid is None:
        return None
    text = re.sub(r"\D", "", str(pmid))
    return text or None


def normalize_pmcid(pmcid: str | None) -> str | None:
    """Normalize a PMCID to the ``PMC<n>`` form."""
    if pmcid is None:
        return None
    match = _PMC_RE.match(str(pmcid).strip())
    if not match:
        text = str(pmcid).strip().upper()
        return text or None
    return f"PMC{match.group(1)}"


def normalize_sequence(sequence: str | None) -> str | None:
    """Normalize an amino-acid sequence: remove whitespace/'*', uppercase."""
    if sequence is None:
        return None
    text = re.sub(r"[\s\*]+", "", str(sequence)).upper()
    return text or None


# Letters observed in protein sequences (standard AA + X/B/Z/U/O/J).
_VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZUO J".replace(" ", ""))


def validate_sequence(sequence: str | None) -> list[str]:
    """Return a list of validation problems for ``sequence`` (empty if OK)."""
    if sequence is None:
        return []
    text = normalize_sequence(sequence) or ""
    problems: list[str] = []
    invalid = sorted(set(text) - _VALID_AA)
    if invalid:
        problems.append(f"sequence contains non-amino-acid characters: {''.join(invalid)}")
    return problems


def sequence_md5(sequence: str | None) -> str | None:
    """Return the MD5 hex digest of the normalized sequence."""
    normalized = normalize_sequence(sequence)
    if not normalized:
        return None
    return hashlib.md5(normalized.encode("utf-8"), usedforsecurity=False).hexdigest()


def sequence_length(sequence: str | None) -> int | None:
    normalized = normalize_sequence(sequence)
    if not normalized:
        return None
    return len(normalized)


def canonical_json(data: Any) -> str:
    """Serialize ``data`` deterministically for hashing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def content_checksum(data: Any) -> str:
    """Return a SHA-256 hex digest of the canonical JSON of ``data``."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def raw_content_checksum(raw: bytes | str) -> str:
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
