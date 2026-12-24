"""Unit tests: RCSB/AlphaFold HTTP adapters with respx (offline, Phase 2 §7)."""

from __future__ import annotations

import httpx
import pytest
import respx

from enzyme_x.core.enums import StructureClassification
from enzyme_x.protein_intelligence.structures.alphafold import AlphaFoldAdapter
from enzyme_x.protein_intelligence.structures.rcsb import RCSBAdapter

RCSB_DATA = "https://data.rcsb.org/rest/v1"
RCSB_SEARCH = "https://search.rcsb.org"
RCSB_FILES = "https://files.rcsb.org"
AF_API = "https://alphafold.ebi.ac.uk/api"


@pytest.fixture()
def rcsb(settings):
    return RCSBAdapter(settings=settings, use_cache=False)


@pytest.fixture()
def alphafold(settings):
    return AlphaFoldAdapter(settings=settings, use_cache=False)


@respx.mock
async def test_rcsb_search_then_fetch(rcsb, rcsb_entry, rcsb_entity) -> None:
    respx.post(f"{RCSB_SEARCH}/rcsbsearch/v2/query").mock(
        return_value=httpx.Response(200, json={"result_set": [{"identifier": "5XJH"}]})
    )
    respx.get(f"{RCSB_DATA}/core/entry/5XJH").mock(
        return_value=httpx.Response(200, json=rcsb_entry)
    )
    respx.get(f"{RCSB_DATA}/core/polymer_entity/5XJH_1").mock(
        return_value=httpx.Response(200, json=rcsb_entity)
    )
    records = await rcsb.search_structures(uniprot_accession="A0A0K8P6T7", limit=5)
    assert len(records) == 1
    record = records[0]
    assert record.external_id == "5XJH"
    assert record.classification is StructureClassification.EXPERIMENTAL
    assert record.resolution == pytest.approx(1.54)
    assert record.chains and record.chains[0].sequence_length == 50
    await rcsb.close()


@respx.mock
async def test_rcsb_get_structure_and_download(rcsb, rcsb_entry, rcsb_entity, tiny_cif) -> None:
    respx.get(f"{RCSB_DATA}/core/entry/5XJH").mock(
        return_value=httpx.Response(200, json=rcsb_entry)
    )
    respx.get(f"{RCSB_DATA}/core/polymer_entity/5XJH_1").mock(
        return_value=httpx.Response(200, json=rcsb_entity)
    )
    record = await rcsb.get_structure("5XJH")
    assert record.external_id == "5XJH"

    respx.get(f"{RCSB_FILES}/download/5XJH.cif").mock(
        return_value=httpx.Response(200, content=tiny_cif.read_bytes())
    )
    data = await rcsb.download_cif("5XJH")
    assert data == tiny_cif.read_bytes()
    await rcsb.close()


@respx.mock
async def test_rcsb_entity_failure_degrades(rcsb, rcsb_entry) -> None:
    respx.get(f"{RCSB_DATA}/core/entry/5XJH").mock(
        return_value=httpx.Response(200, json=rcsb_entry)
    )
    respx.get(f"{RCSB_DATA}/core/polymer_entity/5XJH_1").mock(
        return_value=httpx.Response(404, json={})
    )
    record = await rcsb.get_structure("5XJH")
    assert record.external_id == "5XJH"
    assert record.chains == []
    await rcsb.close()


@respx.mock
async def test_alphafold_get_predictions(alphafold, alphafold_prediction) -> None:
    respx.get(f"{AF_API}/prediction/A0A0K8P6T7").mock(
        return_value=httpx.Response(200, json=alphafold_prediction)
    )
    records = await alphafold.get_predictions("A0A0K8P6T7")
    assert len(records) == 1
    assert records[0].classification is StructureClassification.PREDICTED
    assert records[0].model_version == "v6"
    first = await alphafold.get_prediction("A0A0K8P6T7")
    assert first is not None and first.external_id == "AF-A0A0K8P6T7-F1"
    await alphafold.close()


@respx.mock
async def test_alphafold_download_url(alphafold, tiny_cif) -> None:
    url = "https://alphafold.ebi.ac.uk/files/AF-A0A0K8P6T7-F1-model_v6.cif"
    respx.get(url).mock(return_value=httpx.Response(200, content=tiny_cif.read_bytes()))
    data = await alphafold.download_url(url)
    assert data == tiny_cif.read_bytes()
    await alphafold.close()
