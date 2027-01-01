"""UniProt 500 triage: classify, never guess, and always give a reproduction command."""

from __future__ import annotations

import httpx
import pytest

from enzyme_x.sources.uniprot.client import UniProtAdapter
from enzyme_x.sources.uniprot.diagnose import curl_repro, diagnose, render


def _adapter(handler) -> UniProtAdapter:
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return UniProtAdapter(client=_MockHttpClient(client))


class _MockHttpClient:
    """Minimal stand-in exposing the ``request``/``get_json`` surface the adapter uses."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def request(self, path: str, params=None, **kwargs):
        response = await self._client.get(
            f"https://rest.uniprot.org/uniprotkb{path}", params=params
        )
        if response.status_code >= 500:
            from enzyme_x.core.exceptions import SourceUnavailableError

            raise SourceUnavailableError(
                f"request to {response.request.url} failed after 4 retries: "
                f"HTTP {response.status_code}"
            )
        return response

    async def get_json(self, path: str, params=None, **kwargs):
        response = await self.request(path, params)
        return response.json()


@pytest.mark.asyncio
async def test_a_systematic_5xx_is_classified_without_inventing_a_cause() -> None:
    report = await diagnose("Q6A0I4", adapter=_adapter(lambda request: httpx.Response(500)))
    assert report["conclusion"] == "upstream_5xx"
    assert report["upstream_cause"] == "unknown"
    assert "another network" in report["detail"]
    assert len(report["probes"]) == 3


@pytest.mark.asyncio
async def test_a_single_success_says_the_service_is_reachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "stream" in str(request.url):
            return httpx.Response(200, json={"results": []})
        return httpx.Response(500)

    report = await diagnose("Q6A0I4", adapter=_adapter(handler))
    assert report["conclusion"] == "reachable"
    assert "about that query" in report["detail"]


@pytest.mark.asyncio
async def test_throttling_names_retry_after() -> None:
    report = await diagnose(
        "Q6A0I4",
        adapter=_adapter(lambda request: httpx.Response(429, headers={"Retry-After": "30"})),
    )
    assert report["conclusion"] == "rate_limited"


@pytest.mark.asyncio
async def test_an_unreachable_host_is_blocked_not_upstream_failure() -> None:
    class Unreachable:
        async def request(self, path, params=None, **kwargs):
            raise RuntimeError("TLS/SSL connection has been closed (EOF)")

    adapter = UniProtAdapter(client=Unreachable())
    report = await diagnose("Q6A0I4", adapter=adapter)
    assert report["conclusion"] == "blocked_network"
    assert report["upstream_cause"] == "unknown"
    assert "not evidence about the upstream service" in report["blocked_reason"]


@pytest.mark.asyncio
async def test_an_invalid_accession_is_named_as_such() -> None:
    report = await diagnose("definitely not_an_accession!!")
    assert report["conclusion"] == "invalid_accession"
    assert report["probes"] == []


def test_every_report_carries_a_reproduction_command() -> None:
    commands = curl_repro("Q6A0I4")
    assert len(commands) == 3
    assert all(command.startswith("curl") for command in commands)
    assert any("format=json" in command for command in commands)
    assert any("accession:Q6A0I4" in command for command in commands)


@pytest.mark.asyncio
async def test_the_render_shows_the_verdict_and_the_probes() -> None:
    report = await diagnose("Q6A0I4", adapter=_adapter(lambda request: httpx.Response(500)))
    text = render(report)
    assert "conclusion: upstream_5xx" in text
    assert "entry" in text and "search_one" in text
    assert "reproduce from the failing host" in text
