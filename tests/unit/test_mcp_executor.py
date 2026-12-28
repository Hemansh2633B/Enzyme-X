"""Executor: the single path behind native and MCP calls.

Covers authorisation, the policy engine, guards (rate, concurrency, breaker,
timeout), output caps, provenance, audit redaction and the SSRF guard.
"""

from __future__ import annotations

import time

import pytest

from enzyme_x.harness.contracts import GateDecision, ToolRisk
from enzyme_x.harness.policy import HarnessPolicy
from enzyme_x.mcp.audit import JsonlAuditLog, MemoryAuditSink
from enzyme_x.mcp.errors import McpSsrfBlocked
from enzyme_x.mcp.executor import ToolExecutor
from enzyme_x.mcp.native import NativeToolset
from enzyme_x.mcp.policy import AccessContext, authorize
from enzyme_x.mcp.registry import build_registry
from enzyme_x.mcp.results import ResultStatus
from enzyme_x.mcp.schemas import McpToolSpec, PermissionClass, ServerDescriptor
from enzyme_x.mcp.security import (
    CircuitBreaker,
    ConcurrencyLimiter,
    RateLimiter,
    scoped_environment,
    validate_network_target,
)
from enzyme_x.mcp.servers.outputs import HpcJobsOutput
from enzyme_x.mcp.services import LimitArgs

READER = AccessContext(actor="tester", role="worker", transport="native")


def _executor(settings, session_factory, *, policy=None, audit=None, **kwargs):
    registry = build_registry()
    return registry, ToolExecutor.from_settings(
        registry,
        settings,
        session_factory=session_factory,
        policy=policy,
        audit=audit if audit is not None else MemoryAuditSink(),
        **kwargs,
    )


def _write_registry():
    """A registry with synthetic write/compute tools over harmless services."""
    from enzyme_x.mcp.registry import McpRegistry

    registry = McpRegistry(
        options=__import__("enzyme_x.mcp.registry", fromlist=["ServerOptions"]).ServerOptions(
            include_write_tools=True
        )
    )
    registry.register_server(ServerDescriptor(name="demo", title="Demo", description="d"))
    registry.register_tool(
        McpToolSpec(
            name="demo.write",
            description="staged write (test double over a read service)",
            server="demo",
            input_model=LimitArgs,
            output_model=HpcJobsOutput,
            service="enzyme_x.mcp.services.hpc_jobs",
            permission=PermissionClass.WRITE,
            harness_risk=ToolRisk.STAGED_WRITE,
            allowed_roles=frozenset({"supervisor"}),
        )
    )
    registry.register_tool(
        McpToolSpec(
            name="demo.compute",
            description="expensive compute (test double over a read service)",
            server="demo",
            input_model=LimitArgs,
            output_model=HpcJobsOutput,
            service="enzyme_x.mcp.services.hpc_jobs",
            permission=PermissionClass.COMPUTE,
            harness_risk=ToolRisk.EXPENSIVE_COMPUTE,
            allowed_roles=frozenset({"supervisor"}),
        )
    )
    return registry


# -- native path -------------------------------------------------------------
def test_native_tool_returns_normalised_result_with_provenance(
    settings, session_factory, make_protein
) -> None:
    make_protein(accession="P11111")
    _, executor = _executor(settings, session_factory)
    native = NativeToolset(executor=executor)
    result = native.protein_list(limit=5)
    assert result.ok
    assert result.content["count"] == 1
    assert result.provenance is not None
    assert result.provenance.service == "enzyme_x.mcp.services.protein_list"
    assert result.provenance.permission == "read"
    assert result.provenance.output_checksum
    assert result.source_ids == ("P11111",)


def test_tool_error_is_a_result_not_an_exception(settings, session_factory) -> None:
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool("protein.profile", {"identifier": "NOPE"}, READER)
    assert result.status is ResultStatus.ERROR
    assert "not found" in (result.error or "").lower()


def test_schema_validation_failure_never_reaches_the_service(settings, session_factory) -> None:
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool("protein.list", {"limit": 0}, READER)
    assert result.status is ResultStatus.INVALID
    assert "invalid arguments" in (result.error or "")
    assert "limit" in (result.error or "")

    unknown = executor.execute_tool("protein.list", {"bogus": 1}, READER)
    assert unknown.status is ResultStatus.INVALID


def test_unknown_tool_is_rejected(settings, session_factory) -> None:
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool("nope.nope", {}, READER)
    assert result.status is ResultStatus.INVALID
    assert "unknown MCP tool" in (result.error or "")


# -- permissions and policy --------------------------------------------------
def test_role_not_allowed_is_denied_before_execution(settings, session_factory) -> None:
    registry = _write_registry()
    executor = ToolExecutor.from_settings(
        registry, settings, session_factory=session_factory, audit=MemoryAuditSink()
    )
    worker = AccessContext(actor="w", role="worker", transport="native")
    result = executor.execute_tool("demo.write", {"limit": 1}, worker)
    assert result.status is ResultStatus.DENIED
    assert "not allowed" in (result.error or "")


def test_write_requires_grant_and_authentication(settings, session_factory) -> None:
    registry = _write_registry()
    executor = ToolExecutor.from_settings(
        registry, settings, session_factory=session_factory, audit=MemoryAuditSink()
    )
    unauthenticated = AccessContext(
        actor="s", role="supervisor", authenticated=False, transport="native"
    )
    denied = executor.execute_tool("demo.write", {"limit": 1}, unauthenticated)
    assert denied.status is ResultStatus.DENIED
    assert "grant" in (denied.error or "")

    ungranted = AccessContext(
        actor="s", role="supervisor", authenticated=True, grants=frozenset(), transport="http"
    )
    assert executor.execute_tool("demo.write", {"limit": 1}, ungranted).status is (
        ResultStatus.DENIED
    )

    granted = AccessContext(
        actor="s",
        role="supervisor",
        authenticated=True,
        grants=frozenset({"tool:demo.write"}),
        transport="http",
    )
    allowed = executor.execute_tool("demo.write", {"limit": 1}, granted)
    assert allowed.ok, allowed.error


def test_compute_requires_an_egir_approval_the_mcp_path_cannot_give(
    settings, session_factory
) -> None:
    registry = _write_registry()
    executor = ToolExecutor.from_settings(
        registry, settings, session_factory=session_factory, audit=MemoryAuditSink()
    )
    access = AccessContext(
        actor="s",
        role="supervisor",
        authenticated=True,
        grants=frozenset({"tool:demo.compute"}),
        transport="http",
    )
    result = executor.execute_tool("demo.compute", {"limit": 1}, access)
    assert result.status is ResultStatus.APPROVAL_REQUIRED
    assert "approval" in (result.error or "")


def test_policy_engine_can_deny_a_granted_tool(settings, session_factory) -> None:
    registry = _write_registry()
    policy = HarnessPolicy(denied_tools=frozenset({"demo.write"}))
    executor = ToolExecutor.from_settings(
        registry,
        settings,
        session_factory=session_factory,
        policy=policy,
        audit=MemoryAuditSink(),
    )
    access = AccessContext(
        actor="s",
        role="supervisor",
        authenticated=True,
        grants=frozenset({"tool:demo.write"}),
        transport="http",
    )
    result = executor.execute_tool("demo.write", {"limit": 1}, access)
    assert result.status is ResultStatus.DENIED
    assert "denied" in (result.error or "")


def test_authorize_is_a_pure_decider() -> None:
    spec = McpToolSpec(
        name="demo.read",
        description="read",
        server="demo",
        input_model=LimitArgs,
        output_model=HpcJobsOutput,
        service="enzyme_x.mcp.services.hpc_jobs",
        allowed_roles=frozenset({"critic"}),
    )
    critic = AccessContext(actor="c", role="critic", transport="stdio")
    assert authorize(spec, critic).decision is GateDecision.ALLOW
    worker = AccessContext(actor="w", role="worker", transport="stdio")
    denied = authorize(spec, worker)
    assert denied.decision is GateDecision.DENY
    assert "allowed_roles" in " ".join(denied.requirements)


# -- guards ------------------------------------------------------------------
def test_rate_limit_blocks_the_next_call(settings, session_factory) -> None:
    _, executor = _executor(
        settings, session_factory, rate_limiter=RateLimiter(limit=1, window_seconds=60)
    )
    first = executor.execute_tool("hpc.jobs", {"limit": 1}, READER)
    second = executor.execute_tool("hpc.jobs", {"limit": 1}, READER)
    assert first.ok
    assert second.status is ResultStatus.RATE_LIMITED


def test_circuit_breaker_opens_after_repeated_failures(settings, session_factory) -> None:
    _, executor = _executor(
        settings,
        session_factory,
        breaker=CircuitBreaker(failure_threshold=2, cooldown_seconds=60),
    )
    for _ in range(2):
        executor.execute_tool("protein.profile", {"identifier": "missing"}, READER)
    opened = executor.execute_tool("protein.profile", {"identifier": "missing"}, READER)
    assert opened.status is ResultStatus.CIRCUIT_OPEN


def test_concurrency_cap_refuses_instead_of_queueing(settings, session_factory) -> None:
    _, executor = _executor(settings, session_factory, concurrency=ConcurrencyLimiter(limit=1))
    limiter = executor.concurrency
    with limiter.slot("hpc.jobs"):
        result = executor.execute_tool("hpc.jobs", {"limit": 1}, READER)
    assert result.status is ResultStatus.CONCURRENCY_LIMITED


def test_timeout_is_enforced_and_reported(settings, session_factory, monkeypatch) -> None:
    registry = build_registry()
    executor = ToolExecutor.from_settings(
        registry,
        settings,
        session_factory=session_factory,
        audit=MemoryAuditSink(),
        timeout_cap_seconds=0.2,
    )

    def _slow(arguments, ctx):  # noqa: ANN001, ARG001 - test double
        time.sleep(1.0)
        return {"items": []}

    monkeypatch.setattr("enzyme_x.mcp.executor.resolve_service", lambda path: _slow)
    result = executor.execute_tool("hpc.jobs", {"limit": 1}, READER)
    assert result.status is ResultStatus.TIMEOUT
    assert "timeout" in (result.error or "")


# -- normalisation -----------------------------------------------------------
def test_output_caps_truncate_with_metadata(settings, session_factory, monkeypatch) -> None:
    registry = build_registry()
    executor = ToolExecutor.from_settings(
        registry,
        settings,
        session_factory=session_factory,
        audit=MemoryAuditSink(),
        max_output_bytes=200,
        max_items=2,
    )
    payload = {"items": [{"id": f"row-{index}", "text": "x" * 50} for index in range(10)]}
    monkeypatch.setattr("enzyme_x.mcp.executor.resolve_service", lambda path: lambda a, c: payload)
    result = executor.execute_tool("hpc.jobs", {"limit": 1}, READER)
    assert result.ok
    assert result.truncation.truncated
    assert result.truncation.dropped_items == 8
    assert len(result.content.get("items", [])) <= 2


def test_source_ids_and_warnings_are_lifted_out_of_content(
    settings, session_factory, egir_session
) -> None:
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool(
        "evidence.session_summary", {"session_id": egir_session.id}, READER
    )
    assert result.ok, result.error
    assert egir_session.id in result.source_ids
    assert "source_ids" not in result.content
    assert result.content["session"]["session_id"] == egir_session.id


# -- audit -------------------------------------------------------------------
def test_audit_records_the_call_and_redacts_secrets(settings, session_factory) -> None:
    audit = MemoryAuditSink()
    _, executor = _executor(settings, session_factory, audit=audit)
    result = executor.execute_tool(
        "literature.search",
        {"query": "token=supersecretvalue123 PETase", "limit": 3},
        READER,
    )
    assert result.ok, result.error
    records = list(audit.records())
    assert len(records) == 1
    record = records[0]
    assert record.tool == "literature.search"
    assert record.tool_version
    assert record.decision == "allow"
    assert record.status == "ok"
    assert record.output_checksum
    assert "supersecretvalue123" not in record.arguments_summary
    assert record.arguments_summary


def test_audit_jsonl_is_append_only_and_redacted(tmp_path, settings, session_factory) -> None:
    path = tmp_path / "audit.jsonl"
    log = JsonlAuditLog(path)
    _, executor = _executor(settings, session_factory, audit=log)
    executor.execute_tool("hpc.jobs", {"limit": 1}, READER)
    executor.execute_tool("protein.list", {"limit": 1}, READER)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert "hpc.jobs" in lines[0]
    assert "protein.list" in lines[1]


# -- SSRF --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("url", "resolved"),
    [
        ("http://127.0.0.1/admin", ["127.0.0.1"]),
        ("https://internal.example/x", ["10.0.0.5"]),
        ("https://metadata.example/x", ["169.254.169.254"]),
        ("https://v6.example/x", ["::1"]),
        ("https://cgnat.example/x", ["100.64.1.2"]),
    ],
)
def test_ssrf_guard_blocks_private_and_metadata_targets(url: str, resolved: list[str]) -> None:
    with pytest.raises(McpSsrfBlocked):
        validate_network_target(url, resolver=lambda host: resolved)


def test_ssrf_guard_allows_public_targets() -> None:
    url = validate_network_target(
        "https://europepmc.org/api", resolver=lambda host: ["93.184.216.34"]
    )
    assert url == "https://europepmc.org/api"


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://user:pass@example.org/x",
        "http://localhost:8080/x",
        "http://169.254.169.254/latest/meta-data",
    ],
)
def test_ssrf_guard_rejects_structural_problems(url: str) -> None:
    with pytest.raises(McpSsrfBlocked):
        validate_network_target(url, resolver=lambda host: ["93.184.216.34"])


def test_web_tool_is_absent_unless_network_is_enabled(settings, session_factory) -> None:
    _, executor = _executor(settings, session_factory)
    result = executor.execute_tool("web.fetch_metadata", {"url": "https://example.org"}, READER)
    assert result.status is ResultStatus.INVALID
    assert "unknown MCP tool" in (result.error or "")


def test_web_tool_runs_only_with_grant_and_authenticated_network_scope(
    settings, session_factory
) -> None:
    from enzyme_x.mcp.registry import ServerOptions

    registry = build_registry(ServerOptions(network_enabled=True))
    calls: list[str] = []

    def _fetcher(url: str) -> dict:
        calls.append(url)
        return {
            "status": 200,
            "content_type": "text/html",
            "body": b"<html><title>PETase review</title></html>",
            "truncated": False,
        }

    executor = ToolExecutor.from_settings(
        registry,
        settings,
        session_factory=session_factory,
        audit=MemoryAuditSink(),
        extras={"fetcher": _fetcher, "resolver": lambda host: ["93.184.216.34"]},
    )
    reader = AccessContext(actor="r", role="worker", transport="http")
    denied = executor.execute_tool("web.fetch_metadata", {"url": "https://example.org"}, reader)
    assert denied.status is ResultStatus.DENIED
    assert calls == []

    privileged = AccessContext(
        actor="r",
        role="worker",
        authenticated=True,
        scopes=frozenset({"mcp:network"}),
        grants=frozenset({"tool:web.fetch_metadata"}),
        transport="http",
    )
    allowed = executor.execute_tool(
        "web.fetch_metadata", {"url": "https://example.org"}, privileged
    )
    assert allowed.ok, allowed.error
    assert calls == ["https://example.org"]
    assert allowed.content["title"] == "PETase review"


def test_scoped_environment_passes_only_named_secrets(monkeypatch) -> None:
    monkeypatch.setenv("ENZYME_X_TEST_TOKEN", "value")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leak")
    env = scoped_environment([], base={"PATH": "/bin", "ENZYME_X_TEST_TOKEN": "value"})
    assert "ENZYME_X_TEST_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    scoped = scoped_environment(
        ["ENZYME_X_TEST_TOKEN"], base={"PATH": "/bin", "ENZYME_X_TEST_TOKEN": "value"}
    )
    assert scoped["ENZYME_X_TEST_TOKEN"] == "value"
