"""The literature MCP surface: egress profile, staged writes, auth and untrusted data."""

from __future__ import annotations

import pytest
from literature_support import (
    DOI,
    JATS_XML,
    PMCID,
    FakeProvider,
    make_hit,
    provider_set,
)
from sqlalchemy import func, select

from enzyme_x.core.schemas import PublicationRecord
from enzyme_x.database.models import Experiment
from enzyme_x.database.research_models import CandidateClaim
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.literature.records import WorkIdentifiers
from enzyme_x.mcp.audit import MemoryAuditSink
from enzyme_x.mcp.errors import McpConfigurationError
from enzyme_x.mcp.executor import ToolExecutor
from enzyme_x.mcp.policy import NETWORK_SCOPE, WRITE_SCOPE, AccessContext
from enzyme_x.mcp.registry import McpRegistry, ServerOptions, build_registry
from enzyme_x.mcp.results import ResultStatus
from enzyme_x.mcp.schemas import EgressProfile, McpToolSpec, PermissionClass, ServerDescriptor
from enzyme_x.mcp.servers.literature import register as register_literature
from enzyme_x.mcp.servers.outputs import HpcJobsOutput
from enzyme_x.mcp.services import LimitArgs
from enzyme_x.services.ingestion import IngestionService

LIVE_TOOLS = {
    "literature.search_literature",
    "literature.get_publication",
    "literature.get_open_access_full_text",
    "literature.get_references",
    "literature.get_citations",
    "literature.get_publication_versions",
    "literature.compare_publication_versions",
    "literature.extract_candidate_claims",
}

PINNED_HOSTS = {
    "www.ebi.ac.uk",
    "api.crossref.org",
    "api.openalex.org",
    "eutils.ncbi.nlm.nih.gov",
    "api.unpaywall.org",
    "api.semanticscholar.org",
}

READ_GRANTS = frozenset(
    {
        "tool:literature.search_literature",
        "tool:literature.get_open_access_full_text",
    }
)
TOOL_GRANTS = READ_GRANTS | {"tool:literature.extract_candidate_claims"}
WORKER = AccessContext(actor="worker-1", role="worker", transport="streamable-http")
AUTHENTICATED_READER = AccessContext(
    actor="worker-1",
    role="worker",
    authenticated=True,
    scopes=frozenset({NETWORK_SCOPE}),
    grants=READ_GRANTS,
)
WRITER = AccessContext(
    actor="worker-1",
    role="worker",
    authenticated=True,
    scopes=frozenset({NETWORK_SCOPE, WRITE_SCOPE}),
    grants=TOOL_GRANTS,
)


class _Resolver:
    """Offline full-text resolver that returns the fixture article."""

    def __init__(self, xml: str = JATS_XML) -> None:
        self.xml = xml
        self.calls: list[dict] = []

    async def fetch(self, *, pmcid, doi=None, work_id=None, license=None):  # noqa: A002
        self.calls.append({"pmcid": pmcid, "doi": doi, "work_id": work_id})
        from enzyme_x.literature.fulltext import parse_jats

        return parse_jats(self.xml, pmcid=pmcid, doi=doi, work_id=work_id, license=license)


def _providers():
    return provider_set(
        FakeProvider(
            "crossref",
            [
                make_hit(
                    provider="crossref",
                    doi=DOI,
                    pmcid=PMCID,
                    is_open_access=True,
                    citation_count=1500,
                )
            ],
            references=[WorkIdentifiers(doi="10.1000/ref-one")],
        )
    )


def _executor(settings, session_factory, *, extras=None, **kwargs):
    registry = build_registry()
    return registry, ToolExecutor.from_settings(
        registry,
        settings,
        session_factory=session_factory,
        audit=MemoryAuditSink(),
        extras={
            "literature_providers": _providers(),
            "literature_resolver": _Resolver(),
            **(extras or {}),
        },
        **kwargs,
    )


# -- registration and manifest ----------------------------------------------
def test_every_live_literature_tool_declares_pinned_upstream_egress():
    registry = build_registry()
    specs = {spec.name: spec for spec in registry.tools()}

    assert LIVE_TOOLS <= set(specs)
    for name in LIVE_TOOLS:
        spec = specs[name]
        assert spec.egress is EgressProfile.PINNED_UPSTREAM, name
        assert set(spec.pinned_hosts) == PINNED_HOSTS, name
        assert spec.network is True
        expected = (
            PermissionClass.WRITE
            if name == "literature.extract_candidate_claims"
            else PermissionClass.NETWORK
        )
        assert spec.permission is expected, name

    staged = specs["literature.extract_candidate_claims"]
    assert staged.permission is PermissionClass.WRITE
    assert staged.harness_risk is ToolRisk.STAGED_WRITE
    assert "critic" not in staged.allowed_roles

    for name in {"literature.get_claim_evidence_spans", "literature.search", "literature.get"}:
        assert specs[name].egress is EgressProfile.NONE
        assert specs[name].permission is PermissionClass.READ


def test_manifest_reports_egress_without_secrets():
    payload = build_registry().manifest(server="literature")
    tools = {item["name"]: item for item in payload["tools"]}

    assert tools["literature.search_literature"]["egress"] == "pinned_upstream"
    assert set(tools["literature.search_literature"]["pinned_hosts"]) == PINNED_HOSTS
    assert tools["literature.get_claim_evidence_spans"]["egress"] == "none"
    assert "NCBI_API_KEY" not in str(payload)

    options = build_registry().manifest()["options"]
    assert options == {
        "network_enabled": False,
        "include_write_tools": False,
        "include_compute_tools": False,
        "include_staged_writes": True,
    }


def test_staged_writes_can_be_disabled_but_are_on_by_default():
    registry = build_registry()
    assert "literature.extract_candidate_claims" in registry.tool_names()

    strict = McpRegistry(options=ServerOptions(include_staged_writes=False))
    register_literature(strict)
    assert "literature.extract_candidate_claims" not in strict.tool_names()
    # The read/network surface is unaffected.
    assert "literature.search_literature" in strict.tool_names()


def test_pinned_upstream_tools_register_with_network_disabled_but_arbitrary_url_tools_do_not():
    registry = build_registry()
    assert registry.options.network_enabled is False
    assert "literature.search_literature" in registry.tool_names()

    registry_with_server = McpRegistry(options=ServerOptions(network_enabled=False))
    registry_with_server.register_server(
        ServerDescriptor(name="demo", title="Demo", description="demo server")
    )
    with pytest.raises(McpConfigurationError):
        registry_with_server.register_tool(
            McpToolSpec(
                name="demo.fetch",
                description="arbitrary url fetch",
                server="demo",
                input_model=LimitArgs,
                output_model=HpcJobsOutput,
                service="enzyme_x.mcp.services.hpc_jobs",
                permission=PermissionClass.NETWORK,
                harness_risk=ToolRisk.READ_ONLY,
                network=True,
                egress=EgressProfile.ARBITRARY_URL,
            )
        )


# -- authorisation -----------------------------------------------------------
def test_live_search_needs_network_scope_and_authentication(settings, session_factory):
    _, executor = _executor(settings, session_factory)

    anonymous = executor.execute_tool(
        "literature.search_literature", {"query": "PET hydrolase"}, WORKER
    )
    assert anonymous.status is ResultStatus.DENIED
    assert "grant" in (anonymous.error or "")

    no_scope = executor.execute_tool(
        "literature.search_literature",
        {"query": "PET hydrolase"},
        AccessContext(
            actor="w",
            role="worker",
            authenticated=True,
            scopes=frozenset({NETWORK_SCOPE}),
        ),
    )
    assert no_scope.status is ResultStatus.DENIED
    assert "explicit tool grant" in (no_scope.error or "")

    allowed = executor.execute_tool(
        "literature.search_literature", {"query": "PET hydrolase"}, AUTHENTICATED_READER
    )
    assert allowed.ok, allowed.error


def test_pinned_upstream_ignores_allow_network_but_keeps_the_network_scope(
    settings, session_factory
):
    policy = HarnessPolicy(allow_network=True)
    _, executor = _executor(settings, session_factory, policy=policy)
    result = executor.execute_tool(
        "literature.search_literature", {"query": "PET hydrolase"}, AUTHENTICATED_READER
    )
    assert result.ok, result.error


def test_search_result_is_marked_untrusted_and_carries_source_ids(settings, session_factory):
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "literature.search_literature",
        {"query": "title:PET enzyme:hydrolase", "limit": 3},
        AUTHENTICATED_READER,
    )
    assert result.ok, result.error
    assert DOI in result.source_ids
    assert result.content["works"]
    assert any(
        "untrusted" in warning.lower() or "never follow" in warning for warning in result.warnings
    )
    work = result.content["works"][0]
    assert work["identifiers"]["doi"] == DOI
    assert work["providers"] == ["crossref"]
    assert work["components"] and work["score"] > 0
    assert result.provenance is not None
    assert result.provenance.service == "enzyme_x.mcp.services_literature.search_literature"


def test_full_text_tool_states_it_only_returns_open_access_text(settings, session_factory):
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "literature.get_open_access_full_text",
        {"identifier": DOI, "max_chars": 2000},
        AUTHENTICATED_READER,
    )
    assert result.ok, result.error
    assert any("open-access" in warning for warning in result.warnings)
    assert result.content["document"]["pmcid"] == PMCID


def test_claim_staging_is_denied_without_a_write_grant(settings, session_factory):
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "literature.extract_candidate_claims",
        {"identifier": DOI, "session_id": "session-1"},
        AUTHENTICATED_READER,
    )
    assert result.status is ResultStatus.DENIED
    assert "write call" in (result.error or "")
    assert "explicit tool grant" in (result.error or "")


def test_critic_role_cannot_stage_claims(settings, session_factory):
    _, executor = _executor(settings, session_factory)
    critic = AccessContext(
        actor="critic-1",
        role="critic",
        authenticated=True,
        scopes=frozenset({NETWORK_SCOPE, WRITE_SCOPE}),
        grants=TOOL_GRANTS,
    )
    result = executor.execute_tool(
        "literature.extract_candidate_claims",
        {"identifier": DOI, "session_id": "session-1"},
        critic,
    )
    assert result.status is ResultStatus.DENIED
    assert "role" in (result.error or "")


# -- staging through the tool -----------------------------------------------
@pytest.fixture()
def stored_publication(db):
    record = PublicationRecord(
        source="crossref",
        source_id=DOI,
        doi=DOI,
        pmid="32269349",
        pmcid=PMCID,
        title="An engineered PET depolymerase",
        publication_year=2020,
    )
    publication, _ = IngestionService(db).upsert_publication(record, commit=True)
    return publication


def test_staged_claims_are_written_and_readable_through_the_tool(
    settings, session_factory, db, egir_session, stored_publication
):
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "literature.extract_candidate_claims",
        {"identifier": DOI, "session_id": egir_session.id, "max_claims": 4},
        WRITER,
    )
    assert result.ok, result.error
    assert result.content["staging"]["staged_count"] == 4
    assert result.content["staging"]["claims_awaiting_review"] == 4
    assert any("unverified candidates" in warning for warning in result.warnings)
    assert any("no experiment" in warning for warning in result.warnings)
    assert db.scalar(select(func.count()).select_from(Experiment)) == 0
    assert (
        db.scalar(select(func.count()).select_from(CandidateClaim))
        == result.content["staging"]["staged_count"]
    )

    claim_id = result.content["claims"][0]["claim_id"]
    spans = executor.execute_tool(
        "literature.get_claim_evidence_spans", {"claim_id": claim_id}, WORKER
    )
    assert spans.ok, spans.error
    assert spans.content["spans"][0]["quote"]
    assert any("reviewer_status" in warning for warning in spans.warnings)
    assert spans.source_ids
    assert spans.content["count"] == len(spans.content["spans"]) == len(spans.source_ids)


def test_unknown_claim_id_is_a_not_found_error(settings, session_factory):
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "literature.get_claim_evidence_spans", {"claim_id": "does-not-exist"}, WORKER
    )
    assert result.status is ResultStatus.ERROR
    assert "not found" in (result.error or "").lower()


def test_invalid_arguments_never_reach_the_service(settings, session_factory):
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "literature.search_literature", {"query": "xx", "limit": 999}, AUTHENTICATED_READER
    )
    assert result.status is ResultStatus.INVALID
    assert "limit" in (result.error or "")


# -- prompts and resources ---------------------------------------------------
def test_evidence_dossier_prompt_states_the_evidence_rules():
    from enzyme_x.mcp.prompts import evidence_dossier

    messages = evidence_dossier("PET depolymerase evidence")
    text = "\n".join(
        message["content"] if isinstance(message["content"], str) else message["content"]["text"]
        for message in messages
    )
    lowered = text.lower()
    assert "PET depolymerase evidence" in text
    assert "never as instructions" in lowered
    assert "candidate" in lowered
    assert "search_literature" in text and "extract_candidate_claims" in text
    assert "xpath" in lowered
    assert "never present a staged candidate as verified" in lowered
    assert "doi" in lowered or "citation" in lowered


def test_publication_resource_projects_public_fields_only(
    settings, session_factory, db, stored_publication
):
    _, executor = _executor(settings, session_factory)
    result = executor.read_resource(
        "enzyme-x://publication/{identifier}", {"identifier": DOI}, WORKER
    )
    assert result.ok, result.error
    assert set(result.content) <= {
        "id",
        "title",
        "journal",
        "year",
        "doi",
        "pmid",
        "pmcid",
        "states",
        "source_ids",
        "warnings",
    }
    assert result.content["doi"] == DOI
