"""Unit tests for source adapters (offline, respx-mocked)."""

from __future__ import annotations

import httpx
import pytest
import respx

from enzyme_x.core.exceptions import SourceResponseError, SourceUnavailableError
from enzyme_x.sources.base import HttpSourceClient
from enzyme_x.sources.europe_pmc.client import EuropePMCAdapter, parse_europepmc_result
from enzyme_x.sources.pazy.client import PAZyAdapter, parse_protein
from enzyme_x.sources.uniprot.client import UniProtAdapter, parse_uniprot_entry

PAZY = "https://api.pazy.eu/api"
UNIPROT = "https://rest.uniprot.org/uniprotkb"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def _client(base: str, settings, **kwargs):
    settings.retry_count = 1
    return HttpSourceClient(base, settings=settings, use_cache=False, backoff_base=0.001, **kwargs)


# -- PAZy ---------------------------------------------------------------------


def test_parse_pazy_protein_preserves_oligomer_only(pazy_page) -> None:
    records = [parse_protein(item) for item in pazy_page["results"]]
    assert records[0].name == "IsPETase"
    assert records[0].uniprot_accession == "A0A0K8P6T7"
    assert records[0].organism is not None
    assert records[0].organism.ncbi_taxonomy_id == 1547922
    assert records[0].substrates[0].oligomer_only is False
    # MHETase: oligomer-only must NOT be upgraded to polymer evidence.
    assert records[1].substrates[0].oligomer_only is True
    assert records[0].publications[0].doi == "10.1126/science.aad6359"


def test_parse_pazy_protein_handles_nested_strain_object() -> None:
    # Live PAZy API: strain is a nested object, not a flat string.
    base = {
        "id": 42,
        "name": "LiveExamplePETase",
        "sequence": "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD",
    }
    with_name = parse_protein(
        {
            **base,
            "strain": {
                "id": 1,
                "source": "STRAIN_IDENTIFIER",
                "name": "201-F6",
                "ncbi_taxonomy_id": None,
            },
        }
    )
    assert with_name.strain_identifier == "201-F6"

    # No textual identifier inside the object -> None, never a crash.
    without_name = parse_protein(
        {**base, "strain": {"id": 1, "source": "STRAIN_IDENTIFIER", "ncbi_taxonomy_id": None}}
    )
    assert without_name.strain_identifier is None

    # Legacy flat string encoding still works.
    flat = parse_protein({**base, "strain_identifier": "DSM 12345"})
    assert flat.strain_identifier == "DSM 12345"


@pytest.mark.asyncio
@respx.mock
async def test_pazy_list_and_detail(settings, pazy_page, pazy_detail) -> None:
    mock = respx.mock
    mock.get(f"{PAZY}/proteins/").mock(return_value=httpx.Response(200, json=pazy_page))
    mock.get(f"{PAZY}/proteins/1/").mock(return_value=httpx.Response(200, json=pazy_detail))
    mock.get(f"{PAZY}/proteins/counts/").mock(
        return_value=httpx.Response(200, json={"PET": {"total": 323}})
    )
    adapter = PAZyAdapter(client=_client(PAZY, settings))
    try:
        page = await adapter.list_proteins_page(substrates=["PET"])
        assert page.count == 2
        assert len(page.results) == 2
        detail = await adapter.get_protein(1)
        assert detail.name == "IsPETase"
        assert {s.substrate.abbreviation for s in detail.substrates} == {"PET", "PEF"}
        counts = await adapter.get_counts(substrates=["PET"])
        assert counts["PET"]["total"] == 323
        assert await adapter.health_check() is True
    finally:
        await adapter.close()


@pytest.mark.asyncio
@respx.mock
async def test_pazy_iter_proteins_pagination(settings, pazy_page) -> None:
    respx.get(f"{PAZY}/proteins/").mock(return_value=httpx.Response(200, json=pazy_page))
    adapter = PAZyAdapter(client=_client(PAZY, settings))
    try:
        records = [r async for r in adapter.iter_proteins(substrates=["PET"], max_records=1)]
        assert len(records) == 1
    finally:
        await adapter.close()


@pytest.mark.asyncio
@respx.mock
async def test_pazy_substrates_and_literature(settings) -> None:
    import json
    from pathlib import Path

    subs = json.loads(
        (Path(__file__).parent.parent / "fixtures" / "pazy_substrates.json").read_text()
    )
    respx.get(f"{PAZY}/substrates/").mock(return_value=httpx.Response(200, json=subs))
    respx.get(f"{PAZY}/literature/").mock(
        return_value=httpx.Response(
            200,
            json={"results": [{"id": 5, "doi": "10.1000/test", "title": "T", "year": 2020}]},
        )
    )
    adapter = PAZyAdapter(client=_client(PAZY, settings))
    try:
        substrates = await adapter.list_substrates()
        assert [s.abbreviation for s in substrates] == ["PET", "PEF", "PLA"]
        literature = await adapter.list_literature()
        assert literature[0].doi == "10.1000/test"
    finally:
        await adapter.close()


# -- UniProt --------------------------------------------------------------------


def test_parse_uniprot_entry(uniprot_entry) -> None:
    protein = parse_uniprot_entry(uniprot_entry)
    assert protein.uniprot_accession == "A0A0K8P6T7"
    assert protein.name == "PETase"
    assert protein.sequence_length == uniprot_entry["sequence"]["length"]
    assert "3.1.1.101" in protein.ec_numbers
    assert "Hydrolyzes PET" in str(protein.annotations.get("function"))
    assert protein.annotations.get("active_sites")
    assert protein.external_refs.get("GO") == ["GO:0008152"]
    assert protein.organism is not None
    assert protein.organism.ncbi_taxonomy_id == 1547922


@pytest.mark.asyncio
@respx.mock
async def test_uniprot_get_by_accession(settings, uniprot_entry) -> None:
    respx.get(f"{UNIPROT}/A0A0K8P6T7").mock(return_value=httpx.Response(200, json=uniprot_entry))
    adapter = UniProtAdapter(client=_client(UNIPROT, settings))
    try:
        protein = await adapter.get_by_accession("a0a0k8p6t7")
        assert protein.name == "PETase"
    finally:
        await adapter.close()


# -- Europe PMC --------------------------------------------------------------------


def test_parse_europepmc_result(europepmc_search) -> None:
    pub = parse_europepmc_result(europepmc_search["resultList"]["result"][0])
    assert pub.doi == "10.1126/science.aad6359"
    assert pub.pmid == "26644509"
    assert pub.pmcid == "PMC5103383"
    assert pub.publication_year == 2016
    assert pub.is_open_access is True
    assert "Yoshida S" in pub.authors[0]
    assert "MHET" in (pub.abstract or "")


@pytest.mark.asyncio
@respx.mock
async def test_europepmc_search_and_iter(settings, europepmc_search) -> None:
    respx.get(f"{EPMC}/search").mock(return_value=httpx.Response(200, json=europepmc_search))
    adapter = EuropePMCAdapter(client=_client(EPMC, settings))
    try:
        page = await adapter.search_page("PETase")
        assert page.hit_count == 1
        assert page.results[0].title.startswith("A bacterium")
        records = await adapter.search("PETase")
        assert records[0].doi == "10.1126/science.aad6359"
    finally:
        await adapter.close()


# -- HTTP client reliability ----------------------------------------------------------


@pytest.mark.asyncio
@respx.mock
async def test_http_client_retries_then_succeeds(settings) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"ok": True})

    respx.get("https://example.org/data").mock(side_effect=handler)
    client = _client("https://example.org", settings)
    payload = await client.get_json("/data")
    assert payload == {"ok": True}
    assert calls["n"] == 2
    await client.close()


@pytest.mark.asyncio
@respx.mock
async def test_http_client_404_is_not_retried(settings) -> None:
    respx.get("https://example.org/missing").mock(return_value=httpx.Response(404, text="nope"))
    client = _client("https://example.org", settings)
    with pytest.raises(SourceResponseError):
        await client.get_json("/missing")
    await client.close()


@pytest.mark.asyncio
@respx.mock
async def test_http_client_exhausts_retries_as_unavailable(settings) -> None:
    respx.get("https://example.org/down").mock(return_value=httpx.Response(503, text="down"))
    client = _client("https://example.org", settings)
    with pytest.raises(SourceUnavailableError):
        await client.get_json("/down")
    await client.close()
