"""Unit tests: deterministic + LLM extraction, validation, query expansion."""

from __future__ import annotations

import json

import httpx
import pytest

from enzyme_x.core.enums import EvidenceType
from enzyme_x.core.exceptions import ExtractionError
from enzyme_x.core.schemas import ExperimentRecord, PublicationRecord
from enzyme_x.datasets.validation import validate_experiment_record, validate_protein_record
from enzyme_x.extraction.deterministic import DeterministicExtractor
from enzyme_x.extraction.llm import LLMExtractor
from enzyme_x.research.query import expand_research_topic
from enzyme_x.sources.pazy.client import parse_protein


def test_deterministic_protein_claims_are_curated(pazy_page) -> None:
    proteins = [parse_protein(p) for p in pazy_page["results"]]
    extractor = DeterministicExtractor()
    claims = extractor.extract_from_protein(proteins[0])
    substrate_claims = [c for c in claims if c.claim_type == "substrate_activity"]
    assert substrate_claims
    assert substrate_claims[0].evidence_type == "curated"
    assert substrate_claims[0].experimental_validation is False
    assert substrate_claims[0].review_status == "pending"


def test_oligomer_claim_never_claims_polymer_activity(pazy_page) -> None:
    mhetase = parse_protein(pazy_page["results"][1])
    claims = DeterministicExtractor().extract_from_protein(mhetase)
    oligomer = [c for c in claims if c.claim_type == "oligomer_activity"]
    assert oligomer
    assert "oligomer-only" in oligomer[0].content["assertion"]


def test_publication_claims_are_literature_assertions(europepmc_search) -> None:
    pub = PublicationRecord.model_validate(
        {
            "doi": europepmc_search["resultList"]["result"][0]["doi"],
            "title": europepmc_search["resultList"]["result"][0]["title"],
            "abstract": europepmc_search["resultList"]["result"][0]["abstractText"],
            "source": "europepmc",
        }
    )
    claims = DeterministicExtractor().extract_from_publication(pub)
    assert claims
    for claim in claims:
        assert claim.evidence_type == "literature_assertion"
        assert claim.experimental_validation is False
        assert claim.review_status == "pending"
    types = {c.claim_type for c in claims}
    assert "degradation_product" in types
    assert "assay_condition" in types
    substrates = {c.substrate for c in claims if c.substrate}
    assert "PET" in substrates


def test_experiment_claim_is_experimental_but_pending() -> None:
    experiment = ExperimentRecord(
        endpoint="mass_loss_percent",
        value=0.2,
        unit="%",
        protein_source_id="1",
        substrate_abbreviation="PET",
        source="pazy_assay",
    )
    claims = DeterministicExtractor().extract_from_experiment(experiment)
    assert claims[0].evidence_type == EvidenceType.EXPERIMENTAL.value
    assert claims[0].experimental_validation is True
    assert claims[0].review_status == "pending"


def test_validation_reports_missing_unit_without_inventing(pazy_page) -> None:
    record = validate_experiment_record(
        ExperimentRecord(endpoint="mass_loss_percent", value=1.0, unit=None)
    )
    assert record.valid  # warning only
    assert any("unit" in w for w in record.warnings)
    bad_ph = validate_experiment_record(ExperimentRecord(endpoint="x", value=1, unit="%", ph=99))
    assert not bad_ph.valid


def test_validation_sequence_problems(pazy_page) -> None:
    protein = parse_protein(pazy_page["results"][0])
    report = validate_protein_record(protein)
    assert report.valid


def test_query_expansion() -> None:
    terms = expand_research_topic("PET-degrading enzymes", ["PET"])
    assert "PETase" in terms
    assert len(terms) == len(set(terms))


@pytest.mark.asyncio
async def test_llm_extractor_disabled_by_default(settings) -> None:
    extractor = LLMExtractor.from_settings(settings)
    assert extractor is None


@pytest.mark.asyncio
async def test_llm_extractor_validates_and_marks_pending() -> None:
    text = "PETase hydrolyzes PET to TPA and MHET at 30 °C."

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "local-test-model"
        body = {
            "claims": [
                {
                    "claim_type": "degradation_product",
                    "substrate": "PET",
                    "evidence_type": "experimental",
                    "experimental_validation": True,
                    "content": {"assertion": "PETase produces TPA and MHET"},
                    "extracted_text": "PETase hydrolyzes PET to TPA and MHET at 30 °C.",
                },
                {
                    "claim_type": "substrate_activity",
                    "content": {"assertion": "fabricated claim"},
                    "extracted_text": "this text is not in the source",
                },
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(body)}}]},
        )

    transport = httpx.MockTransport(handler)
    extractor = LLMExtractor(
        base_url="http://localhost:11434/v1",
        model="local-test-model",
        transport=transport,
    )
    claims = await extractor.extract_from_text_async(
        text, context={"source_database": "europepmc", "publication_doi": "10.1/test"}
    )
    # The unsupported claim is dropped; the supported one is downgraded.
    assert len(claims) == 1
    assert claims[0].extraction_method == "llm"
    assert claims[0].review_status == "pending"
    assert claims[0].experimental_validation is False
    assert claims[0].evidence_type != "experimental"


@pytest.mark.asyncio
async def test_llm_extractor_unconfigured_raises() -> None:
    extractor = LLMExtractor(base_url="", model="")
    with pytest.raises(ExtractionError):
        await extractor.extract_from_text_async("some text")
