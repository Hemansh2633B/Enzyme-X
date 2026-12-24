"""Unit tests: identifiers, enums, schemas, config."""

from __future__ import annotations

import pytest

from enzyme_x.config import Settings
from enzyme_x.core.enums import EvidenceStatus, EvidenceType, MaterialCategory, ReviewStatus
from enzyme_x.core.identifiers import (
    content_checksum,
    is_plausible_accession,
    normalize_accession,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_sequence,
    sequence_md5,
)
from enzyme_x.core.schemas import ProteinRecord


def test_normalize_doi() -> None:
    assert normalize_doi("https://doi.org/10.1126/Science.AAD6359") == "10.1126/science.aad6359"
    assert normalize_doi("doi:10.1000/XYZ123") == "10.1000/xyz123"
    assert normalize_doi("") is None
    assert normalize_doi(None) is None


def test_normalize_accession_and_validity() -> None:
    assert normalize_accession(" a0a0k8p6t7 ") == "A0A0K8P6T7"
    assert is_plausible_accession("A0A0K8P6T7")
    assert not is_plausible_accession("")
    assert not is_plausible_accession("x")


def test_normalize_pmid_pmcid() -> None:
    assert normalize_pmid("PMID: 26644509 ") == "26644509"
    assert normalize_pmcid("PMC5103383") == "PMC5103383"
    assert normalize_pmcid("5103383") == "PMC5103383"


def test_sequence_normalization_and_md5() -> None:
    assert normalize_sequence(" mkt a*\n") == "MKTA"
    digest = sequence_md5("MKTA")
    assert digest == sequence_md5("mkta")
    assert len(digest or "") == 32


def test_protein_record_normalizes_sequence_and_accession() -> None:
    protein = ProteinRecord(name="X", sequence=" mkta ", uniprot_accession="a0a0k8p6t7")
    assert protein.sequence == "MKTA"
    assert protein.uniprot_accession == "A0A0K8P6T7"
    assert protein.sequence_length == 4
    assert protein.sequence_md5 == sequence_md5("MKTA")


def test_enum_classification_keeps_categories_distinct() -> None:
    assert EvidenceType.from_label("computational") is EvidenceType.COMPUTATIONAL
    assert EvidenceType.from_label("literature") is EvidenceType.LITERATURE_ASSERTION
    assert EvidenceType.from_label(None) is EvidenceType.UNKNOWN
    assert ReviewStatus.from_label("verified") is ReviewStatus.ACCEPTED
    assert MaterialCategory.from_label("oligomer") is MaterialCategory.OLIGOMER
    assert EvidenceStatus.from_label("predicted") is EvidenceStatus.INFERRED


def test_content_checksum_is_stable() -> None:
    assert content_checksum({"b": 1, "a": 2}) == content_checksum({"a": 2, "b": 1})


def test_settings_defaults_and_llm_disabled(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "d", database_url=None)
    assert not settings.llm_enabled
    assert settings.resolved_database_url.startswith("sqlite:///")
    assert (tmp_path / "d" / "cache").is_dir()


def test_settings_llm_enabled(tmp_path) -> None:
    settings = Settings(
        data_dir=tmp_path / "d",
        llm_base_url="http://localhost:11434/v1",
        llm_model="local-model",
        llm_extra_headers='{"X-Test": "1"}',
    )
    assert settings.llm_enabled
    assert settings.llm_headers() == {"X-Test": "1"}
    assert "llm_api_key" not in settings.model_dump_public()


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_none_sequence_stays_none(raw) -> None:
    protein = ProteinRecord(name="X", sequence=raw)
    assert protein.sequence is None
    assert protein.sequence_length is None
