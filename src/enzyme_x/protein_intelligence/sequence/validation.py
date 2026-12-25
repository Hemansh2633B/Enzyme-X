"""Sequence validation (Phase 2 §3.2).

Rules: never silently remove or replace residues. The *original* sequence
is always preserved by callers; analysis normalization (whitespace removal,
uppercasing, and stripping a single trailing termination ``*``) is explicit,
documented, and reported. Unsupported symbols make a sequence ``invalid``
unless an explicit policy says otherwise — ambiguous residues (B/Z/X/U/O/J)
are valid-with-warnings and are preserved as-is.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from pydantic import Field

from enzyme_x.core.enums import SequenceValidationStatus
from enzyme_x.core.schemas import NormalizedModel

VALIDATION_VERSION = "1.0.0"

STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA = frozenset("BZ XUOJ".replace(" ", ""))
# U = selenocysteine, O = pyrrolysine (non-standard but real); J/B/Z/X ambiguous.
KNOWN_AA = STANDARD_AA | AMBIGUOUS_AA

MIN_LENGTH_WARNING = 10
LONG_LENGTH_WARNING = 10000


def normalize_sequence_for_analysis(sequence: str | None) -> str | None:
    """Documented analysis normalization (does not alter stored originals).

    Removes whitespace, uppercases, and strips a *single trailing* ``*``
    termination marker (formatting convention). Internal ``*`` characters
    are left intact so validation can flag them.
    """
    if sequence is None:
        return None
    text = re.sub(r"\s+", "", str(sequence)).upper()
    if text.endswith("*") and not text.endswith("**"):
        text = text[:-1]
    return text or None


def sequence_sha256(sequence: str | None) -> str | None:
    """SHA-256 hex digest of the analysis-normalized sequence."""
    normalized = normalize_sequence_for_analysis(sequence)
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class SequenceValidationReport(NormalizedModel):
    """Structured validation outcome for one sequence."""

    protein_id: str | None = None
    external_id: str | None = None
    sequence_sha256: str | None = None
    sequence_md5_phase1: str | None = None
    length: int = 0
    is_valid: bool = False
    status: SequenceValidationStatus = SequenceValidationStatus.INVALID
    model_supported: bool | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    ambiguous_residue_count: int = 0
    ambiguous_residues: dict[str, int] = Field(default_factory=dict)
    invalid_residue_count: int = 0
    invalid_residues: dict[str, int] = Field(default_factory=dict)
    contains_termination_symbol: bool = False
    has_internal_termination: bool = False
    has_trailing_termination: bool = False
    gap_count: int = 0
    validation_version: str = VALIDATION_VERSION

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def validate_sequence(
    sequence: str | None,
    *,
    protein_id: str | None = None,
    external_id: str | None = None,
    sequence_md5_phase1: str | None = None,
    model_max_residues: int | None = None,
    allow_unsupported_symbols: bool = False,
) -> SequenceValidationReport:
    """Validate ``sequence`` and return a structured report.

    ``model_max_residues`` describes a selected model's single-window
    capacity: longer sequences are *not* invalid — the embedding layer
    handles them with overlapping windows — so this only sets
    ``model_supported``/warnings, never truncation.
    """
    report = SequenceValidationReport(
        protein_id=protein_id,
        external_id=external_id,
        sequence_md5_phase1=sequence_md5_phase1,
    )
    if sequence is None or not str(sequence).strip():
        report.errors.append("sequence is empty or missing")
        return report

    raw = str(sequence)
    normalized = normalize_sequence_for_analysis(raw) or ""
    report.sequence_sha256 = sequence_sha256(normalized)
    report.length = len(normalized)

    upper_raw = re.sub(r"\s+", "", raw).upper()
    report.contains_termination_symbol = "*" in upper_raw
    report.has_trailing_termination = upper_raw.endswith("*")
    report.has_internal_termination = "*" in normalized
    report.gap_count = normalized.count("-") + normalized.count(".")

    if report.has_trailing_termination:
        report.warnings.append(
            "trailing termination symbol '*' present (stripped only in the "
            "analysis-normalized copy; the original is preserved)"
        )
    if report.has_internal_termination:
        report.errors.append("internal termination symbol '*' found (unsupported)")

    counts = Counter(normalized)
    ambiguous = {aa: counts[aa] for aa in sorted(AMBIGUOUS_AA) if counts.get(aa)}
    invalid = {
        ch: n for ch, n in counts.items() if ch not in KNOWN_AA and ch not in ("*", "-", ".")
    }
    report.ambiguous_residue_count = sum(ambiguous.values())
    report.ambiguous_residues = ambiguous
    report.invalid_residue_count = sum(invalid.values())
    report.invalid_residues = invalid
    if ambiguous:
        report.warnings.append(
            f"ambiguous/non-standard residues preserved as-is: {ambiguous} "
            "(B=Asx, Z=Glx, X=unknown, U=selenocysteine, O=pyrrolysine, J=Leu/Ile)"
        )
    if invalid:
        message = f"unsupported symbols present: {invalid}"
        if allow_unsupported_symbols:
            report.warnings.append(message + " (allowed by explicit policy)")
        else:
            report.errors.append(message)
    if report.gap_count:
        report.errors.append(
            f"alignment gap characters present ({report.gap_count}); "
            "ungapped protein sequences are required"
        )

    if report.length == 0:
        report.errors.append("sequence is empty after normalization")
    elif report.length < MIN_LENGTH_WARNING:
        report.warnings.append(
            f"sequence is very short ({report.length} residues); descriptors "
            "and embeddings may be uninformative"
        )
    if report.length > LONG_LENGTH_WARNING:
        report.warnings.append(
            f"sequence is extremely long ({report.length} residues); "
            "windowed embedding processing required"
        )

    if model_max_residues is not None:
        report.model_supported = True
        if report.length > model_max_residues:
            report.warnings.append(
                f"sequence length {report.length} exceeds single-window model "
                f"capacity {model_max_residues}; overlapping windowing will cover "
                "the full sequence (never truncated)"
            )

    # Phase-1 sequence_length consistency is checked by callers via length.
    if report.errors:
        report.status = SequenceValidationStatus.INVALID
        report.is_valid = False
    elif report.warnings:
        report.status = SequenceValidationStatus.VALID_WITH_WARNINGS
        report.is_valid = True
    else:
        report.status = SequenceValidationStatus.VALID
        report.is_valid = True
    return report


def find_duplicate_sequences(
    entries: list[tuple[str | None, str | None]],
) -> dict[str, list[str | None]]:
    """Group ``(identifier, sequence)`` entries by SHA-256; return duplicates only."""
    groups: dict[str, list[str | None]] = {}
    for identifier, sequence in entries:
        digest = sequence_sha256(sequence)
        if digest is None:
            continue
        groups.setdefault(digest, []).append(identifier)
    return {digest: ids for digest, ids in groups.items() if len(ids) > 1}
