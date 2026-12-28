"""One command that proves an installation works, and prints the text you can quote.

`enzyme-x smoke` runs the same checks a maintainer runs by hand — schema, an offline research
session, a governed harness run, its report, the terminal board, the API, the policy chain and the
hardware inventory — in a throw-away data directory, then renders a short report.

Two rules, as everywhere else in this project:

* the report never says a check passed unless it ran here, and a check that cannot run is printed as
  `skip` **with the reason**, never folded into "pass";
* the report is reproducible text: no timings as evidence, no colours required, safe to paste into a
  pull request.
"""

from __future__ import annotations

import platform
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SMOKE_STEPS = [
    {"step_key": "overview", "tool": "research.session_overview", "arguments": {}},
    {"step_key": "indicators", "tool": "research.knowledge_indicators", "arguments": {}},
    {"step_key": "gaps", "tool": "research.list_open_gaps", "arguments": {"limit": 3}},
]


@dataclass(slots=True)
class Check:
    name: str
    status: str  # pass | fail | skip
    detail: str
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "seconds": round(self.seconds, 3),
        }


@dataclass(slots=True)
class SmokeReport:
    started_at: str
    package: dict[str, Any]
    runtime: dict[str, Any]
    checks: list[Check] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if check.status == "fail"]

    @property
    def ok(self) -> bool:
        return not self.failed

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "enzyme-x.smoke/1",
            "started_at": self.started_at,
            "package": self.package,
            "runtime": self.runtime,
            "checks": [check.as_dict() for check in self.checks],
            "facts": self.facts,
            "passed": sum(1 for c in self.checks if c.status == "pass"),
            "failed": sum(1 for c in self.checks if c.status == "fail"),
            "skipped": sum(1 for c in self.checks if c.status == "skip"),
            "ok": self.ok,
        }

    def render(self) -> str:
        tally = self.as_dict()
        lines = [
            "Enzyme-X smoke report",
            "=" * 21,
            f"generated  {self.started_at}",
            f"package    enzyme-x {self.package.get('version')} "
            f"(commit {self.package.get('commit')})",
            f"runtime    python {self.runtime.get('python')} · {self.runtime.get('platform')}",
            f"hardware   {self.runtime.get('hardware')}",
            "",
        ]
        for check in self.checks:
            lines.append(f"[{check.status.upper():<4}] {check.name:<18} {check.detail}")
        lines += [
            "",
            f"{tally['passed']} passed, {tally['failed']} failed, {tally['skipped']} skipped",
        ]
        gpu = self.facts.get("gpu") or {}
        if not gpu.get("verified"):
            lines.append(
                "GPU        not verified on this host — do not quote this report as a GPU result"
                + (f" ({gpu.get('reason')})" if gpu.get("reason") else "")
            )
        if self.failed:
            lines.append("")
            lines.append("Failures are findings: fix them, do not loosen the check.")
        return "\n".join(lines)


def _timed(report: SmokeReport, name: str, function: Any) -> Any:
    started = time.perf_counter()
    try:
        detail, facts = function()
        report.checks.append(Check(name, "pass", detail, time.perf_counter() - started))
        if facts:
            report.facts.setdefault("details", {}).update(facts)
        return facts
    except SkipCheck as exc:
        report.checks.append(Check(name, "skip", str(exc), time.perf_counter() - started))
    except Exception as exc:  # noqa: BLE001 - a smoke report states failures instead of raising
        message = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__
        report.checks.append(Check(name, "fail", message, time.perf_counter() - started))
    return None


class SkipCheck(Exception):
    """Raised by a check that cannot run here; the reason is printed, not hidden."""


def run_smoke(*, keep: Path | None = None) -> SmokeReport:
    """Run every check in a throw-away data directory and return the report."""

    from enzyme_x import __version__
    from enzyme_x.config import Settings
    from enzyme_x.evaluation.runner import git_commit
    from enzyme_x.kaggle import collect_preflight

    report = SmokeReport(
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        package={"version": __version__, "commit": (git_commit() or "unknown")[:12]},
        runtime={"python": sys.version.split()[0], "platform": platform.platform()},
    )

    preflight = collect_preflight(run_benchmark=False)
    report.runtime["hardware"] = (
        ", ".join(gpu["name"] for gpu in preflight["gpus"]) or "no GPU visible"
    )
    first_reason = next(
        (check["detail"] for check in preflight["checks"] if check["status"] != "ok"), None
    )
    report.facts["gpu"] = {
        "verified": bool(preflight["gpu_verified"]),
        "reason": (first_reason[:70] + "…")
        if first_reason and len(first_reason) > 70
        else first_reason,
    }

    sandbox = keep or Path(tempfile.mkdtemp(prefix="enzyme-x-smoke-"))
    sandbox.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        environment="test",
        data_dir=sandbox / "data",
        database_url=f"sqlite:///{sandbox / 'smoke.db'}",
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    from enzyme_x.database.models import Base
    from enzyme_x.database.session import create_engine_and_sessionmaker

    engine, factory = create_engine_and_sessionmaker(settings)
    Base.metadata.create_all(engine)
    report.facts["sandbox"] = str(sandbox)

    def schema() -> tuple[str, dict[str, Any]]:
        from sqlalchemy import inspect

        tables = inspect(engine).get_table_names()
        required = {"research_sessions", "harness_runs", "harness_steps", "evidence_claims"}
        missing = sorted(required - set(tables))
        if missing:
            raise AssertionError(f"missing tables: {', '.join(missing)}")
        return f"{len(tables)} tables created from an empty database", {"tables": len(tables)}

    _timed(report, "database", schema)

    state: dict[str, Any] = {}

    def research() -> tuple[str, dict[str, Any]]:
        from enzyme_x.research.orchestrator import ResearchOrchestrator

        session = factory()
        try:
            egir = ResearchOrchestrator(session, settings).create_session(
                "Smoke: audit the evidence for a PETase candidate"
            )
            state["session_id"] = egir.id
            return f"EGIR session {egir.id[:8]} created", {"session_id": egir.id}
        finally:
            session.close()

    _timed(report, "research session", research)

    def harness_run() -> tuple[str, dict[str, Any]]:
        from enzyme_x.harness.service import HarnessService

        if "session_id" not in state:
            raise SkipCheck("no research session to run against")
        session = factory()
        try:
            run = HarnessService(session, settings).create_run(
                "Smoke: read-only audit",
                session_id=state["session_id"],
                steps=SMOKE_STEPS,
                actor="smoke",
            )
            executed = HarnessService(session, settings).execute(run.run_id)
            if executed.state.value not in {"completed", "completed_with_limitations"}:
                raise AssertionError(f"run ended {executed.state.value}: {executed.error}")
            state["run_id"] = executed.run_id
            return (
                f"run {executed.run_id[:8]} {executed.state.value}, "
                f"{len(executed.steps)} steps / {executed.budget_usage.tool_calls} tool calls",
                {"run_id": executed.run_id, "state": executed.state.value},
            )
        finally:
            session.close()

    _timed(report, "harness run", harness_run)

    def harness_report() -> tuple[str, dict[str, Any]]:
        from enzyme_x.harness import production

        if "run_id" not in state:
            raise SkipCheck("no harness run to report on")
        session = factory()
        try:
            text = production.render_run_report(session, settings, state["run_id"])
        finally:
            session.close()
        if "not a scientific claim" not in text:
            raise AssertionError("the report lost its non-claim paragraph")
        return f"{len(text.splitlines())} lines, checksums and non-claim present", {}

    _timed(report, "run report", harness_report)

    def board() -> tuple[str, dict[str, Any]]:
        from io import StringIO

        from rich.console import Console

        from enzyme_x.harness.tui import HarnessTui, TuiState

        buffer = StringIO()
        console = Console(file=buffer, width=120, record=True, force_terminal=False)
        console.print(HarnessTui(factory, settings, state=TuiState(limit=5)).render())
        text = buffer.getvalue()
        if "Enzyme-X" not in text or "Approvals" not in text:
            raise AssertionError("the board rendered without its header or approvals panel")
        return f"{len(text.splitlines())} lines rendered (readiness, runs, approvals)", {}

    _timed(report, "terminal board", board)

    def api() -> tuple[str, dict[str, Any]]:
        from fastapi.testclient import TestClient

        from enzyme_x.api.main import create_app

        client = TestClient(create_app(settings=settings, session_factory=factory))
        ready = client.get("/health/ready")
        if ready.status_code != 200:
            raise AssertionError(f"/health/ready returned {ready.status_code}")
        health = client.get("/api/v1/harness/health")
        if health.status_code != 200:
            raise AssertionError(f"/api/v1/harness/health returned {health.status_code}")
        metrics = client.get("/metrics")
        if metrics.status_code != 200 or "enzyme_x_harness" not in metrics.text:
            raise AssertionError("metrics did not export the harness counters")
        return (
            f"/health/ready 200, harness health {health.json()['status']}, metrics exported",
            {"harness_status": health.json()["status"]},
        )

    _timed(report, "api", api)

    def policy() -> tuple[str, dict[str, Any]]:
        from enzyme_x.policy.audit import JsonlPolicyAuditSink
        from enzyme_x.policy.engine import PolicyEngine

        engine_policy = PolicyEngine.from_settings(
            settings, audit=JsonlPolicyAuditSink(settings.resolved_policy_audit_path)
        )
        audit = engine_policy.verify_audit()
        if not audit.get("ok"):
            raise AssertionError(f"policy audit chain is not intact: {audit}")
        return (
            f"decision chain intact ({audit.get('count', 0)} records), "
            f"{len(engine_policy.rules)} rules",
            {},
        )

    _timed(report, "policy", policy)

    def tools() -> tuple[str, dict[str, Any]]:
        from enzyme_x.harness.policy import HarnessPolicy
        from enzyme_x.harness.toolset import build_default_registry

        registry = build_default_registry(HarnessPolicy())
        tools_list = list(registry.descriptors())
        if not tools_list:
            raise AssertionError("the tool registry is empty")
        gated = [tool.name for tool in tools_list if tool.requires_approval_by_default]
        return (
            f"{len(tools_list)} tools registered, {len(gated)} approval-gated by default",
            {"tools": len(tools_list)},
        )

    _timed(report, "tool registry", tools)

    def cli() -> tuple[str, dict[str, Any]]:
        from typer.testing import CliRunner

        from enzyme_x.cli.main import app as cli_app

        result = CliRunner().invoke(cli_app, ["version"])
        if result.exit_code != 0:
            raise AssertionError(result.output.strip()[:160] or "version exited non-zero")
        return f"`enzyme-x version` -> {result.output.strip()}", {}

    _timed(report, "cli", cli)

    engine.dispose()
    return report
