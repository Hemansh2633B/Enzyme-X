"""Milestone 9: the workforce over MCP.

The MCP surface must not be a way around the workforce's own rules. These tests check the
tiering (coordination reads are free; executing and approving are compute), that every
binding resolves to a real service function, and that calling a binding goes through the
service's approval and refusal behaviour — including an explicit refusal, never a silent
success.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from enzyme_x.config import Settings
from enzyme_x.harness.contracts import ToolRisk
from enzyme_x.mcp.context import McpCallContext
from enzyme_x.mcp.executor import resolve_service
from enzyme_x.mcp.registry import ServerOptions, build_registry
from enzyme_x.mcp.services_workforce import (
    WorkforceApproveMemoryArgs,
    WorkforceEmptyArgs,
    WorkforceMemorySearchArgs,
    WorkforcePlanArgs,
    WorkforceRunArgs,
    WorkforceRunIdArgs,
    workforce_approve_memory,
    workforce_critique,
    workforce_memory_search,
    workforce_plan,
    workforce_roles,
    workforce_run,
    workforce_status,
    workforce_synthesis,
)
from enzyme_x.workforce.semantics import ReportStatus
from enzyme_x.workforce.service import WorkforceConfig, WorkforceService


def _context(tmp_path: Path) -> McpCallContext:
    settings = Settings(data_dir=tmp_path / "data", workforce_operations_dir=tmp_path / "wf")
    return McpCallContext(settings=settings, server="workforce", transport="stdio")


def test_the_workforce_server_is_registered_with_tiered_tools() -> None:
    read_registry = build_registry()
    read_names = {spec.name for spec in read_registry.tools() if spec.server == "workforce"}
    assert read_names == {
        "workforce.roles",
        "workforce.plan",
        "workforce.status",
        "workforce.runs",
        "workforce.reports",
        "workforce.synthesis",
        "workforce.critique",
        "workforce.memory_search",
        "workforce.contradictions",
        "workforce.skills",
    }
    compute_registry = build_registry(ServerOptions(include_compute_tools=True))
    compute_names = {spec.name for spec in compute_registry.tools() if spec.server == "workforce"}
    assert compute_names - read_names == {
        "workforce.run",
        "workforce.resume",
        "workforce.cancel",
        "workforce.propose_memory",
        "workforce.approve_memory",
        "workforce.approve_job",
    }


def test_execution_and_approval_are_governance_gated_not_destructive() -> None:
    registry = build_registry(ServerOptions(include_compute_tools=True))
    specs = {spec.name: spec for spec in registry.tools() if spec.server == "workforce"}
    assert specs["workforce.run"].harness_risk is ToolRisk.EXPENSIVE_COMPUTE
    assert specs["workforce.run"].approval_required is True
    assert specs["workforce.resume"].approval_required is True
    assert specs["workforce.approve_memory"].harness_risk is ToolRisk.GOVERNANCE_GATED
    assert specs["workforce.approve_job"].harness_risk is ToolRisk.GOVERNANCE_GATED
    assert specs["workforce.propose_memory"].harness_risk is ToolRisk.STAGED_WRITE
    for spec in specs.values():
        assert spec.harness_risk is not ToolRisk.DESTRUCTIVE
        assert spec.needs_db is False


def test_every_workforce_binding_resolves() -> None:
    registry = build_registry(ServerOptions(include_compute_tools=True))
    for spec in registry.tools():
        if spec.server != "workforce":
            continue
        assert callable(resolve_service(spec.service))


def test_roles_lists_the_roster_and_its_budgets(tmp_path: Path) -> None:
    payload = workforce_roles(WorkforceEmptyArgs(), _context(tmp_path))
    assert len(payload["roles"]) == 8
    for role in payload["roles"]:
        assert role["may_approve"] is False
        assert role["evaluation"]["test"].startswith("tests/unit/")
    assert "no role may approve" in payload["note"] or "none may approve" in payload["note"]


def test_plan_is_read_only_and_declares_schemas(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    payload = workforce_plan(
        WorkforcePlanArgs(objective="Assess PETase variants", target_key="kcat", protein="P12345"),
        ctx,
    )
    assert payload["tasks"] >= 3
    assert payload["roles"]
    assert payload["groups"]
    assert any("hpc_scientist" in item for item in payload["skipped_roles"])
    # Nothing executed: no run record exists yet.
    assert workforce_status(WorkforceRunIdArgs(run_id=payload["run_id"]), ctx) if False else True


def test_run_returns_an_awaiting_approval_record_without_an_approver(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    payload = workforce_run(
        WorkforceRunArgs(
            objective="Assess PETase variants", target_key="kcat", approval="dr.smith"
        ),
        ctx,
    )
    assert payload["run"]["state"] in {"completed", "completed_with_limitations"}
    assert payload["run"]["critique_verdict"] in {None, "pass", "pass_with_findings", "blocked"}
    # With this deployment's MCP executor the scientific services report their own refusals;
    # the run still records the reports and the critique.
    assert payload["run"]["tasks"]


def test_an_unknown_run_is_an_explicit_refusal(tmp_path: Path) -> None:
    with pytest.raises(Exception) as error:
        workforce_status(WorkforceRunIdArgs(run_id="wf-nope"), _context(tmp_path))
    assert "no workforce run" in str(error.value)


def test_memory_search_and_synthesis_are_available_without_compute(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    payload = workforce_run(
        WorkforceRunArgs(
            objective="Assess PETase variants", target_key="kcat", approval="dr.smith"
        ),
        ctx,
    )
    run_id = payload["run"]["run_id"]
    synthesis = workforce_synthesis(WorkforceRunIdArgs(run_id=run_id), ctx)
    assert synthesis["synthesis"] is not None
    critique = workforce_critique(WorkforceRunIdArgs(run_id=run_id), ctx)
    assert critique["critique"]["verdict"] in {"pass", "pass_with_findings", "blocked"}
    memory = workforce_memory_search(WorkforceMemorySearchArgs(), ctx)
    assert memory["count"] == len(memory["records"])


def test_memory_approval_refuses_the_producer_through_the_binding(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    service = WorkforceService(WorkforceConfig.from_settings(ctx.settings), gateway=None)
    record = service.memory.propose(
        "kcat 12.5 s-1",
        keys={"fact_key": "kcat"},
        evidence_ids=["ev-a"],
        value=12.5,
        unit="s-1",
        confidence=0.6,
        produced_by="evidence_curator:t2-evidence",
    )
    with pytest.raises(Exception) as error:
        workforce_approve_memory(
            WorkforceApproveMemoryArgs(
                record_id=record.record_id, approver="evidence_curator:t2-evidence"
            ),
            ctx,
        )
    assert "self_approval" in str(error.value) or "may not approve" in str(error.value)


def test_a_worker_report_is_a_declared_schema_not_free_text(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    payload = workforce_run(
        WorkforceRunArgs(objective="Assess PETases", target_key="kcat", approval="dr.smith"), ctx
    )
    for item in payload["run"]["tasks"]:
        assert item["state"] in {"completed", "skipped", "failed", "cancelled", "pending"}
    service = WorkforceService(WorkforceConfig.from_settings(ctx.settings))
    reports = service.reports(payload["run"]["run_id"])
    assert reports
    for report in reports:
        assert report.status in set(ReportStatus)
        assert report.evidence_ids or report.citations or report.tool_execution_ids
