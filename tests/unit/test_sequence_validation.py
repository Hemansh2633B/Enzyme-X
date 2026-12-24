"""Unit tests: sequence validation, checksums, FASTA (Phase 2 §4)."""

from __future__ import annotations

import pytest

from enzyme_x.core.enums import SequenceValidationStatus
from enzyme_x.protein_intelligence.sequence.fasta import (
    parse_fasta,
    parse_fasta_file,
    write_fasta,
)
from enzyme_x.protein_intelligence.sequence.validation import (
    find_duplicate_sequences,
    normalize_sequence_for_analysis,
    sequence_sha256,
    validate_sequence,
)

SEQ = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"


def test_normalize_whitespace_case_and_trailing_stop() -> None:
    assert normalize_sequence_for_analysis("mkt ayia\n") == "MKTAYIA"
    assert normalize_sequence_for_analysis("MKT*") == "MKT"
    assert normalize_sequence_for_analysis("MKT**") == "MKT**"
    assert normalize_sequence_for_analysis(None) is None
    assert normalize_sequence_for_analysis("   ") is None


def test_sha256_matches_normalized_sequence() -> None:
    import hashlib

    expected = hashlib.sha256(SEQ.encode()).hexdigest()
    assert sequence_sha256(SEQ) == expected
    assert sequence_sha256(SEQ.lower()) == expected
    assert sequence_sha256(None) is None


def test_valid_sequence() -> None:
    report = validate_sequence(SEQ)
    assert report.status is SequenceValidationStatus.VALID
    assert report.is_valid is True
    assert report.length == 50
    assert report.errors == []


def test_empty_and_missing_sequences_are_invalid() -> None:
    for seq in (None, "", "   "):
        report = validate_sequence(seq)
        assert report.status is SequenceValidationStatus.INVALID
        assert report.is_valid is False


def test_internal_stop_and_gaps_are_errors() -> None:
    report = validate_sequence("MKT*A")
    assert report.status is SequenceValidationStatus.INVALID
    assert any("*" in e for e in report.errors)

    report = validate_sequence("MKT-AY")
    assert report.status is SequenceValidationStatus.INVALID
    assert any("-" in e or "gap" in e.lower() for e in report.errors)


def test_unsupported_symbols_are_errors_by_default() -> None:
    report = validate_sequence("MKT1AY%")
    assert report.status is SequenceValidationStatus.INVALID


def test_ambiguous_residues_warn_but_stay_valid() -> None:
    report = validate_sequence("MKXAYBZK")
    assert report.is_valid is True
    assert report.status is SequenceValidationStatus.VALID_WITH_WARNINGS
    assert report.warnings


def test_long_sequence_warns_for_model_but_stays_valid() -> None:
    long_seq = "A" * 5000
    report = validate_sequence(long_seq, model_max_residues=1022)
    assert report.is_valid is True
    # Windowing covers the full sequence, so the model still supports it —
    # but the report must make the capacity exceedance explicit.
    assert report.status is SequenceValidationStatus.VALID_WITH_WARNINGS
    assert any("capacity" in w.lower() for w in report.warnings)


def test_duplicate_finder_groups_by_sha256() -> None:
    entries = [
        ("a", SEQ),
        ("b", SEQ.lower()),
        ("c", "ACDE"),
        ("d", None),
    ]
    groups = find_duplicate_sequences(entries)
    assert len(groups) == 1
    (ids,) = groups.values()
    assert ids == ["a", "b"]


def test_fasta_round_trip_preserves_originals(tmp_path) -> None:
    path = tmp_path / "in.fasta"
    path.write_text(">P12345 description here\nmktayia\nkrq\n>P99999\nACDE\n")
    records = list(parse_fasta_file(path))
    assert [r.identifier for r in records] == ["P12345", "P99999"]
    assert records[0].description == "description here"
    # Original (unnormalized) sequence preserved on the record.
    assert records[0].sequence == "mktayiakrq"
    assert records[0].normalized_sequence == "MKTAYIAKRQ"

    out = tmp_path / "out.fasta"
    meta = write_fasta(records, out)
    assert meta["record_count"] == 2
    reread = list(parse_fasta_file(out))
    assert [r.identifier for r in reread] == ["P12345", "P99999"]


def test_parse_fasta_gzip_and_text(tmp_path) -> None:
    import gzip

    text = ">id1\nACDE\n>id2\nFGHI\n"
    records = parse_fasta(text)
    assert len(records) == 2
    assert records[1].identifier == "id2"
    gz = tmp_path / "x.fa.gz"
    gz.write_bytes(gzip.compress(text.encode()))
    assert [r.identifier for r in parse_fasta_file(gz)] == ["id1", "id2"]


@pytest.mark.parametrize("seq", ["MKT*", "MK T", "mkt"])
def test_normalization_is_documented_and_idempotent(seq: str) -> None:
    once = normalize_sequence_for_analysis(seq)
    assert normalize_sequence_for_analysis(once) == once
