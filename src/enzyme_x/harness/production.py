"""Production surface for the execution harness: health, models, timeline, approvals, artefacts.

Everything an operator, an API client or the dashboard needs to *operate* a governed research
session, built on the M-H1 harness rather than beside it:

* :func:`harness_health` — a readiness report with remediation lines, never a bare boolean;
* :func:`model_catalogue` — providers and role routing with **environment-variable names only**
  (the existing ``HarnessConfig.describe`` already refuses values; this module adds nothing that
  could leak one);
* :func:`run_timeline` — the persisted event stream plus the derived step/tool-call view, so a
  stalled run can be explained a day later;
* :func:`approval_queue` — what is waiting for a human, with the risk that made it wait;
* :func:`artefact_index` / :func:`resolve_artefact` — metadata for every produced artefact and a
  path resolved under the data root, so an HTTP download cannot escape it;
* :func:`render_run_report` — a reproducible Markdown report (objective, plan, provenance,
  checksums, limitations, approvals) that names the package version and commit;
* :func:`mcp_status` — registered MCP servers with their transports and tool counts, no secrets.

Reports and payloads label *what kind of knowledge* a row is: experimental evidence, literature
claim, computational prediction or hypothesis. The harness never promotes one to another.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from enzyme_x.core.exceptions import DataValidationError, NotFoundError
from enzyme_x.core.security import confined_path
from enzyme_x.harness.contracts import (
    TERMINAL_RUN_STATES,
    HarnessRunState,
)
from enzyme_x.harness.errors import HarnessStateError
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

#: Where tool-produced artefacts are written unless a tool says otherwise.
ARTEFACT_SUBDIR = "harness/artifacts"

CHECK_OK = "ok"
CHECK_DEGRADED = "degraded"
CHECK_FAILED = "failed"
CHECK_UNKNOWN = "unknown"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _enum_value(value: Any) -> Any:
    """Enums belong in a payload as their value, never as ``EnumName.MEMBER``."""

    return getattr(value, "value", value)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    return str(value)


def _check(name: str, status: str, detail: str, remediation: str | None = None) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, "remediation": remediation}


# --------------------------------------------------------------------------- health


def harness_health(db: Any, settings: Any, *, service: Any = None) -> dict[str, Any]:
    """Readiness of the harness for this deployment.

    ``status`` is ``ready`` / ``degraded`` / ``unavailable``: a missing optional dependency
    degrades (the deterministic engine still works) while a disabled harness or an unreachable
    database is unavailable. Each check carries the command or setting that would fix it.
    """

    checks: list[dict[str, Any]] = []

    enabled = bool(getattr(settings, "harness_enabled", True))
    checks.append(
        _check(
            "harness_enabled",
            CHECK_OK if enabled else CHECK_FAILED,
            "the harness is enabled" if enabled else "ENZYME_X_HARNESS_ENABLED=false",
            None if enabled else "set ENZYME_X_HARNESS_ENABLED=true to create runs",
        )
    )

    try:
        db.execute(select(1))
        checks.append(_check("database", CHECK_OK, "the database answers a trivial query", None))
        database_ready = True
    except Exception as exc:  # noqa: BLE001 - a probe reports, it does not raise
        database_ready = False
        checks.append(
            _check(
                "database",
                CHECK_FAILED,
                str(exc).strip().splitlines()[0][:300],
                "run `enzyme-x init` (or check ENZYME_X_DATABASE_URL)",
            )
        )

    from enzyme_x.harness.service import engine_capabilities

    engines = engine_capabilities(settings)
    available = [engine.engine.value for engine in engines if engine.available]
    missing = [engine.engine.value for engine in engines if not engine.available]
    checks.append(
        _check(
            "engines",
            CHECK_OK if "deterministic" in available else CHECK_FAILED,
            f"available: {', '.join(available) or 'none'}; "
            f"not installed: {', '.join(missing) or 'none'}",
            None
            if not missing
            else "install the optional extras: harness (LangGraph) or deepagents",
        )
    )

    checkpoint_kind = "unknown"
    try:
        store = service.checkpoint_store if service is not None else _checkpoint_store(settings)
        checkpoint_kind = getattr(store, "kind", type(store).__name__)
        root = getattr(settings, "resolved_harness_checkpoint_dir", None)
        writable = bool(root) and Path(str(root)).parent.exists()
        checks.append(
            _check(
                "checkpoints",
                CHECK_OK if writable else CHECK_DEGRADED,
                f"{checkpoint_kind} store at {root}"
                + ("" if writable else " (parent directory does not exist yet)"),
                None if writable else "ensure ENZYME_X_DATA_DIR is writable",
            )
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(
            _check(
                "checkpoints", CHECK_FAILED, str(exc)[:300], "ensure the data directory is usable"
            )
        )

    from enzyme_x.harness.policy import HarnessPolicy

    try:
        policy = HarnessPolicy.from_settings(settings)
        described = policy.describe()
        checks.append(
            _check(
                "policy",
                CHECK_OK,
                f"approval risks: {', '.join(described['approval_risks']) or 'none'}; "
                f"denied tools: {', '.join(described['denied_tools']) or 'none'}",
                None,
            )
        )
        policy_payload = described
    except Exception as exc:  # noqa: BLE001
        policy_payload = {}
        checks.append(
            _check("policy", CHECK_FAILED, str(exc)[:300], "review ENZYME_X_HARNESS_* policy")
        )

    mcp_installed = _installed("mcp")
    checks.append(
        _check(
            "mcp",
            CHECK_OK if mcp_installed else CHECK_DEGRADED,
            "the `mcp` package is installed"
            if mcp_installed
            else "the `mcp` package is not installed; MCP servers cannot be served",
            None if mcp_installed else "install the optional mcp extra and restart",
        )
    )

    providers = 0
    models: dict[str, Any] = {}
    try:
        from enzyme_x.agent_harness.config import HarnessConfig

        models = HarnessConfig.from_settings(settings).describe()
        providers = int(models.get("providers_configured") or 0)
        checks.append(
            _check(
                "model_providers",
                CHECK_OK if providers else CHECK_DEGRADED,
                f"{providers} provider(s) configured; deterministic engine needs none",
                None if providers else "set provider env vars (names in `enzyme-x harness models`)",
            )
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(
            _check(
                "model_providers", CHECK_DEGRADED, str(exc)[:300], "check ENZYME_X_HARNESS_CONFIG"
            )
        )

    failed = [check for check in checks if check["status"] == CHECK_FAILED]
    degraded = [check for check in checks if check["status"] == CHECK_DEGRADED]
    if not database_ready or not enabled or any(c["name"] == "engines" for c in failed):
        status = "unavailable"
    elif failed or degraded:
        status = "degraded"
    else:
        status = "ready"

    return {
        "status": status,
        "harness_enabled": enabled,
        "database_ready": database_ready,
        "checkpoint_store": checkpoint_kind,
        "engines_available": available,
        "engines_missing": missing,
        "providers_configured": providers,
        "policy": policy_payload,
        "checks": checks,
        "checked_at": _iso(_utcnow()),
        "notes": [
            "A degraded check means an optional capability is absent; the deterministic engine "
            "still runs and no network call is made.",
            "Health never reports a provider as configured from a credential value: only whether "
            "the named environment variable is present.",
        ],
    }


def _checkpoint_store(settings: Any) -> Any:
    from enzyme_x.harness.checkpoint import FileCheckpointStore, MemoryCheckpointStore

    try:
        return FileCheckpointStore(
            settings.resolved_harness_checkpoint_dir,
            max_records=settings.harness_max_checkpoints_per_run,
        )
    except OSError:  # pragma: no cover - read-only deployments
        return MemoryCheckpointStore()


def _installed(package: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(package) is not None


# --------------------------------------------------------------------------- models


def model_catalogue(settings: Any) -> dict[str, Any]:
    """Provider and role routing, described without credential material.

    ``HarnessConfig.describe`` renders each provider with the *name* of its API-key environment
    variable and a boolean for whether that variable is set — the value never enters the payload.
    This function passes it through and adds the offline posture.
    """

    from enzyme_x.agent_harness.config import HarnessConfig

    described = HarnessConfig.from_settings(settings).describe()
    providers = list(described.get("providers") or [])
    models = list(described.get("models") or [])
    roles = described.get("roles") or {}
    routes = [
        {
            "role": role,
            "provider": config.get("provider"),
            "model": config.get("model"),
            "temperature": config.get("temperature"),
        }
        for role, config in roles.items()
    ]
    configured = [
        provider
        for provider in providers
        if provider.get("api_key_present") or provider.get("base_url_configured")
    ]
    return {
        "enabled": bool(described.get("enabled")),
        "engine": described.get("engine"),
        "checkpoint_backend": described.get("checkpoint_backend"),
        "providers": providers,
        "models": models,
        "routes": routes,
        "limits": described.get("limits"),
        "routing": described.get("routing"),
        "telemetry": described.get("telemetry"),
        "providers_configured": len(configured),
        "configured_providers": [provider.get("name") for provider in configured],
        "offline": not configured,
        "redaction": {
            "value_policy": "environment-variable names only; values are never serialised",
            "checked_fields": ["api_key_env", "base_url_env", "organization_env"],
        },
        "notes": [
            "A route names a provider and a model alias; it does not promise the model is "
            "reachable.",
            "The deterministic engine needs no provider and makes no network call.",
            "Licence obligations for each model are in docs/models/MODEL_LICENSING_REGISTER.md.",
        ],
    }


# -------------------------------------------------------------------------- events


def run_timeline(db: Any, run_id: str, *, limit: int = 400) -> dict[str, Any]:
    """The persisted event stream for one run, plus the derived step and tool-call view."""

    from enzyme_x.database.research_models import ResearchEvent
    from enzyme_x.harness.repository import HarnessRepository

    repo = HarnessRepository(db)
    row = repo.get_run(run_id)
    events = list(
        db.scalars(
            select(ResearchEvent)
            .where(ResearchEvent.session_id == row.session_id)
            .order_by(ResearchEvent.created_at.asc())
            .limit(limit)
        )
    )
    scoped = [
        event
        for event in events
        if str((event.payload or {}).get("run_id") or "") == run_id
        or str(event.correlation_id or "") == run_id
    ]
    steps = repo.steps_for(run_id)
    invocations = repo.invocations_for(run_id)
    return {
        "run_id": run_id,
        "session_id": row.session_id,
        "state": row.state,
        "thread_id": row.thread_id,
        "events": [
            {
                "event_type": event.event_type,
                "at": _iso(event.created_at),
                "state_from": event.state_from,
                "state_to": event.state_to,
                "payload": _bounded(event.payload or {}),
            }
            for event in scoped
        ],
        "steps": [
            {
                "step_key": step.step_key,
                "tool": step.tool_name,
                "status": _enum_value(step.status),
                "attempts": step.attempts,
                "gate": _enum_value(step.gate),
                "risk": step.risk,
                "started_at": _iso(step.started_at),
                "finished_at": _iso(step.finished_at),
                "error": step.error,
                "requirements": list(step.requirements or []),
            }
            for step in sorted(steps, key=lambda row: (row.step_index or 0, row.step_key))
        ],
        "tool_calls": [
            {
                "execution_id": invocation.execution_id,
                "tool": invocation.tool_name,
                "service": invocation.service,
                "status": invocation.status,
                "gate": invocation.gate,
                "evidence_class": invocation.evidence_class,
                "started_at": _iso(invocation.started_at),
                "finished_at": _iso(invocation.finished_at),
                "duration_ms": invocation.duration_ms,
                "input_checksum": invocation.input_checksum,
                "output_checksum": invocation.output_checksum,
                "artifacts": list(invocation.artifacts or []),
                "error": invocation.error,
            }
            for invocation in invocations
        ],
        "checkpoint_sequence": int(row.checkpoint_sequence or 0),
        "resumable": HarnessRunState(row.state) not in TERMINAL_RUN_STATES,
        "notes": [
            "Timestamps are UTC and come from the persisted event/step rows, not from the client.",
            "`evidence_class` on a tool call says what kind of knowledge it produced.",
        ],
    }


def _bounded(payload: dict[str, Any], *, limit: int = 600) -> dict[str, Any]:
    """Bound the free text an event payload can carry into a UI."""

    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            out[key] = value[:limit]
        elif isinstance(value, (int, float, bool)) or value is None:
            out[key] = value
        else:
            out[key] = json.loads(json.dumps(value, default=str)) if value else value
    return out


# ----------------------------------------------------------------------- approvals


def approval_queue(db: Any, *, limit: int = 100) -> dict[str, Any]:
    """Runs and steps waiting for a human, with the risk and requirement that stopped them."""

    from enzyme_x.harness.repository import HarnessRepository

    repo = HarnessRepository(db)
    rows = [
        *repo.list_runs(state=HarnessRunState.AWAITING_APPROVAL.value, limit=limit),
        *repo.list_runs(limit=limit),
    ]
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for row in rows:
        if row.id in seen:
            continue
        seen.add(row.id)
        state = HarnessRunState(row.state)
        if state in TERMINAL_RUN_STATES:
            continue
        steps = repo.steps_for(row.id)
        waiting = [step for step in steps if step.status == "awaiting_approval"]
        if not waiting:
            # No step is waiting: a run that merely sits in awaiting_approval after a refusal
            # must not look like a decision is still owed.
            continue
        for step in waiting:
            items.append(
                {
                    "run_id": row.id,
                    "session_id": row.session_id,
                    "objective": (row.objective or "")[:300],
                    "state": row.state,
                    "step_key": step.step_key,
                    "tool": step.tool_name,
                    "risk": step.risk,
                    "requirements": list(step.requirements or []),
                    "reason": step.error,
                    "requested_at": _iso(step.started_at or step.created_at or row.created_at),
                }
            )
    items.sort(key=lambda item: item.get("requested_at") or "", reverse=True)
    return {
        "count": len(items),
        "items": items,
        "notes": [
            "Approving records an EGIR research decision naming a human actor; the API never "
            "approves on its own behalf.",
            "A rejected step is marked blocked and the run can still be inspected and cancelled.",
        ],
    }


# ----------------------------------------------------------------------- artefacts


def artefact_index(db: Any, settings: Any, run_id: str) -> dict[str, Any]:
    """Metadata for every artefact a run produced. Contents are fetched through a resolved path."""

    from enzyme_x.harness.repository import HarnessRepository

    repo = HarnessRepository(db)
    repo.get_run(run_id)
    root = Path(settings.data_dir)
    items: list[dict[str, Any]] = []
    for invocation in repo.invocations_for(run_id):
        for ref in invocation.artifacts or []:
            path = _safe_location(root, ref.get("location") if isinstance(ref, dict) else None)
            items.append(
                {
                    "name": ref.get("name") if isinstance(ref, dict) else str(ref),
                    "tool": invocation.tool_name,
                    "execution_id": invocation.execution_id,
                    "sha256": ref.get("sha256") if isinstance(ref, dict) else None,
                    "bytes": ref.get("bytes") if isinstance(ref, dict) else None,
                    "description": ref.get("description") if isinstance(ref, dict) else None,
                    "downloadable": path is not None,
                    "download_path": f"/api/v1/harness/runs/{run_id}/artifacts/"
                    + str(ref.get("name") if isinstance(ref, dict) else ref),
                }
            )
    return {
        "run_id": run_id,
        "count": len(items),
        "items": items,
        "root": str(root),
        "notes": [
            "Only artefacts stored under the data directory are downloadable; anything else is "
            "reported as metadata with downloadable=false.",
        ],
    }


def _safe_location(root: Path, location: str | None) -> Path | None:
    if not location:
        return None
    try:
        candidate = Path(location)
        if candidate.is_absolute():
            resolved = candidate.resolve()
            if root.resolve() not in resolved.parents:
                return None
            return resolved if resolved.is_file() else None
        path = confined_path(root, candidate)
    except (DataValidationError, OSError):
        return None
    return path if path.is_file() else None


def resolve_artefact(db: Any, settings: Any, run_id: str, name: str) -> Path:
    """Resolve one artefact to a file inside the data root, or raise a typed error."""

    index = artefact_index(db, settings, run_id)
    for item in index["items"]:
        if item["name"] != name:
            continue
        if not item["downloadable"]:
            raise HarnessStateError(
                "artefact exists but is not stored under the data directory",
                {"run_id": run_id, "name": name},
            )
        from enzyme_x.harness.repository import HarnessRepository

        for invocation in HarnessRepository(db).invocations_for(run_id):
            for ref in invocation.artifacts or []:
                if isinstance(ref, dict) and ref.get("name") == name:
                    path = _safe_location(Path(settings.data_dir), ref.get("location"))
                    if path is not None:
                        return path
    raise NotFoundError("harness_artifact", f"{run_id}/{name}")


# --------------------------------------------------------------------------- MCP


def mcp_status(settings: Any) -> dict[str, Any]:
    """Registered MCP servers, their transports and tool counts. Configuration only, no secrets."""

    from enzyme_x.mcp.registry import registry_from_settings

    try:
        registry = registry_from_settings(settings)
    except Exception as exc:  # noqa: BLE001 - a broken registry is a reported state
        return {
            "available": False,
            "error": str(exc).strip().splitlines()[0][:300],
            "servers": [],
            "notes": ["Fix the MCP configuration before serving; no server is exposed on error."],
        }
    servers = []
    tools_total = 0
    for descriptor in registry.servers():
        tools = registry.tools(descriptor.name)
        tools_total += len(tools)
        servers.append(
            {
                "name": descriptor.name,
                "title": descriptor.title,
                "description": descriptor.description,
                "transports": [transport.value for transport in descriptor.transports],
                "tools": len(tools),
                "tool_names": [tool.name for tool in tools][:50],
                "limitations": list(descriptor.limitations),
            }
        )
    payload = {
        "available": _installed("mcp"),
        "servers": servers,
        "count": len(servers),
        "tools_total": tools_total,
        "options": registry.options.__dict__,
        "notes": [
            "Remote MCP servers are trusted explicitly (ENZYME_X_MCP_EXTERNAL_*); an untrusted "
            "server is never called, see docs/mcp/05-external-servers.md.",
            "No credential value is returned here; only server names, transports and counts.",
        ],
    }
    return payload


# ------------------------------------------------------------------------ report


def render_run_report(db: Any, settings: Any, run_id: str) -> str:
    """A Markdown report a reviewer can reproduce a session from, months later."""

    from enzyme_x.evaluation.runner import package_version
    from enzyme_x.harness.service import HarnessService

    service = HarnessService(db, settings)
    view = service.view(run_id)
    timeline = run_timeline(db, run_id)
    artefacts = artefact_index(db, settings, run_id)

    lines: list[str] = [
        f"# Harness run report — {run_id}",
        "",
        f"- **Objective:** {view.objective}",
        f"- **EGIR session:** `{view.session_id}`"
        + (f" (iteration `{view.iteration_id}`)" if view.iteration_id else ""),
        f"- **Engine:** {view.engine.value}",
        f"- **State:** {view.state.value}",
        f"- **Started:** {_iso(view.started_at) or '—'}"
        f"  **Finished:** {_iso(view.finished_at) or '—'}",
        f"- **Budget:** {view.budget_usage.steps}/{view.budget.max_steps} steps, "
        f"{view.budget_usage.tool_calls}/{view.budget.max_tool_calls} tool calls, "
        f"{view.budget_usage.seconds:.1f}/{view.budget.max_seconds:.0f} s",
        f"- **Checkpoints:** {view.checkpoint_sequence} "
        f"(store: {getattr(service.checkpoint_store, 'kind', 'unknown')})",
        f"- **Package:** enzyme-x {package_version()}",
        "",
        "## Plan",
        "",
    ]
    if view.plan is None:
        lines.append(
            "No persisted plan (a planner produced none, or the run stopped before planning)."
        )
    else:
        lines.extend(
            [
                f"Planner: `{view.plan.planner}` v{view.plan.planner_version}"
                + (f" — {view.plan.rationale}" if view.plan.rationale else ""),
                "",
                "| # | Step | Tool | Required | Purpose |",
                "|---|---|---|---|---|",
            ]
        )
        for index, step in enumerate(view.plan.steps, start=1):
            lines.append(
                f"| {index} | `{step.step_key}` | `{step.tool}` | "
                f"{'yes' if step.required else 'no'} | {step.purpose or '—'} |"
            )

    lines.extend(
        [
            "",
            "## Steps",
            "",
            "| Step | Tool | Status | Attempts | Gate | Error |",
            "|---|---|---|---|---|---|",
        ]
    )
    if not timeline["steps"]:
        lines.append("| — | — | no step recorded | — | — | — |")
    for step in timeline["steps"]:
        lines.append(
            f"| `{step['step_key']}` | `{step['tool']}` | {step['status']} | {step['attempts']} | "
            f"{step['gate'] or '—'} | {(step['error'] or '—')[:120]} |"
        )

    lines.extend(
        [
            "",
            "## Tool calls and provenance",
            "",
            "`evidence_class` says what kind of knowledge a call produced. A tool call is not a "
            "verified fact.",
            "",
            "| Tool | Service | Status | Evidence class | Duration | Output checksum |",
            "|---|---|---|---|---|---|",
        ]
    )
    if not timeline["tool_calls"]:
        lines.append("| — | — | no tool call recorded | — | — | — |")
    for call in timeline["tool_calls"]:
        lines.append(
            f"| `{call['tool']}` | `{call['service']}` | {call['status']} | "
            f"{call['evidence_class'] or 'unknown'} | {call['duration_ms'] or 0} ms | "
            f"`{(call['output_checksum'] or '—')[:16]}` |"
        )

    lines.extend(["", "## Artefacts", ""])
    if artefacts["count"] == 0:
        lines.append("No artefact was produced.")
    else:
        lines.extend(["| Name | Bytes | SHA-256 | Stored |", "|---|---|---|---|"])
        for item in artefacts["items"]:
            lines.append(
                f"| `{item['name']}` | "
                f"{item['bytes'] if item['bytes'] is not None else '—'} | "
                f"`{(item['sha256'] or '—')[:16]}` | "
                f"{'yes' if item['downloadable'] else 'metadata only'} |"
            )

    lines.extend(["", "## Event timeline", "", "| When | Event | Transition |", "|---|---|---|"])
    if not timeline["events"]:
        lines.append("| — | no event recorded | — |")
    for event in timeline["events"]:
        transition = (
            f"{event['state_from']} → {event['state_to']}"
            if event["state_from"] or event["state_to"]
            else "—"
        )
        lines.append(f"| {event['at'] or '—'} | {event['event_type']} | {transition} |")

    if view.pending_step:
        lines.extend(
            [
                "",
                "## Awaiting approval",
                "",
                f"Step `{view.pending_step}` is waiting for a human decision"
                + (f": {view.pending_reason}" if view.pending_reason else "."),
                f"Approve with `enzyme-x harness approve {view.run_id} {view.pending_step} "
                f"--actor <name>`.",
            ]
        )

    lines.extend(["", "## Limitations and non-claims", ""])
    limitations = [*view.limitations, *(view.error and [view.error] or [])]
    if limitations:
        lines.extend(f"- {line}" for line in limitations)
    else:
        lines.append("- None recorded by the run.")
    lines.extend(
        [
            "- This report records what the tools returned. It is not a scientific claim and it "
            "does not promote a computational prediction or a literature claim to experimental "
            "evidence.",
            "- Numbers reproduce only with the same package version, settings and inputs; the "
            "checksums above are the reproducible part.",
            "",
        ]
    )
    return "\n".join(lines)


# ------------------------------------------------------------------------ pause


def pause(service: Any, run_id: str, *, reason: str = "", actor: str = "operator") -> Any:
    """Pause a live run so it can be resumed later. Terminal runs cannot be paused."""

    row = service.repo.get_run(run_id)
    state = HarnessRunState(row.state)
    if state in TERMINAL_RUN_STATES:
        raise HarnessStateError(
            "harness run is terminal and cannot be paused",
            {"run_id": run_id, "state": row.state},
        )
    if state is HarnessRunState.PAUSED:
        return service.view(run_id)
    from enzyme_x.database.research_models import ResearchEvent

    previous = row.state
    row.state = HarnessRunState.PAUSED.value
    service.db.add(
        ResearchEvent(
            session_id=row.session_id,
            event_type="harness_run_paused",
            state_from=previous,
            state_to=HarnessRunState.PAUSED.value,
            payload={
                "run_id": run_id,
                "reason": (reason or "paused by operator")[:300],
                "actor": actor,
            },
        )
    )
    service.db.commit()
    logger.info("harness run %s paused by %s", run_id, actor)
    return service.view(run_id)


def reject_step(
    service: Any, run_id: str, step_key: str, *, actor: str, rationale: str = ""
) -> Any:
    """Refuse a pending step: recorded as an EGIR decision and marked blocked."""

    if not actor.strip():
        raise HarnessStateError(
            "a refusal requires a named, accountable actor",
            {"run_id": run_id, "step_key": step_key},
        )
    row = service.repo.get_run(run_id)
    if HarnessRunState(row.state) in TERMINAL_RUN_STATES:
        raise HarnessStateError(
            "harness run is terminal; decisions are no longer accepted",
            {"run_id": run_id, "state": row.state},
        )
    step = service.repo.step_by_key(run_id, step_key)
    if step is None:
        raise NotFoundError("harness_step", f"{run_id}/{step_key}")
    tool_name = step.tool_name
    risk = step.risk
    from enzyme_x.harness.contracts import StepExecution, StepStatus
    from enzyme_x.research.governance import record_decision

    decision = record_decision(
        service.db,
        session_id=row.session_id,
        decision_type="harness_step_rejection",
        actor=actor,
        rationale=rationale or f"reject {step_key}",
        metadata={"run_id": run_id, "step_key": step_key, "tool": tool_name},
    )
    service.repo.upsert_step(
        run_id,
        StepExecution(
            step_key=step.step_key,
            tool=tool_name,
            status=StepStatus.BLOCKED,
            attempts=step.attempts,
            error="rejected by operator",
            requirements=list(step.requirements or []),
        ),
        risk=risk,
        arguments=step.arguments or {},
        step_index=step.step_index or 0,
    )
    if row.pending_step == step_key:
        row.pending_step = None
        row.pending_reason = None
    if HarnessRunState(row.state) is HarnessRunState.AWAITING_APPROVAL:
        # The refusal ends this attempt; the run stays inspectable and resumable by an operator.
        row.state = HarnessRunState.PAUSED.value
    from enzyme_x.database.research_models import ResearchEvent

    service.db.add(
        ResearchEvent(
            session_id=row.session_id,
            event_type="harness_step_rejected",
            payload={
                "run_id": run_id,
                "step_key": step_key,
                "actor": actor,
                "decision_id": decision.id if decision else None,
            },
        )
    )
    service.db.commit()
    return service.view(run_id)


def requirements_for(settings: Any) -> dict[str, Any]:
    """The optional-dependency matrix, so a deployment can prove what is installed."""

    from enzyme_x.harness.service import engine_capabilities

    return {
        "core": {"installed": True, "detail": "deterministic engine, tools, policy, checkpoints"},
        "engines": [engine.model_dump(mode="json") for engine in engine_capabilities(settings)],
        "optional_packages": {
            package: _installed(package)
            for package in (
                "mcp",
                "langgraph",
                "deepagents",
                "torch",
                "sklearn",
                "catboost",
                "xgboost",
            )
        },
        "notes": [
            "Core installs nothing heavy: no torch, no LangGraph, no MCP, no GPU.",
            "Each optional extra is reported as installed or not — never assumed.",
        ],
    }


def prometheus_lines(db: Any) -> list[str]:
    """Harness counters for ``/metrics``. Counts only — no objective, tool argument or text.

    A scrape must never fail the exporter, so an unreachable database yields a single zeroed
    gauge with a comment rather than an exception.
    """

    from sqlalchemy import func, select

    from enzyme_x.database.harness_models import HarnessRun, HarnessStep, HarnessToolInvocation

    lines = [
        "# HELP enzyme_x_harness_runs Harness runs by state.",
        "# TYPE enzyme_x_harness_runs gauge",
        "# HELP enzyme_x_harness_tool_calls_total Persisted harness tool calls.",
        "# TYPE enzyme_x_harness_tool_calls_total counter",
        "# HELP enzyme_x_harness_approvals_pending Steps waiting for a human decision.",
        "# TYPE enzyme_x_harness_approvals_pending gauge",
        "# HELP enzyme_x_harness_ready 1 when the deterministic engine and database are usable.",
        "# TYPE enzyme_x_harness_ready gauge",
    ]
    try:
        state_counts = dict(
            db.execute(select(HarnessRun.state, func.count()).group_by(HarnessRun.state)).all()
        )
        tool_calls = int(db.scalar(select(func.count()).select_from(HarnessToolInvocation)) or 0)
        pending = int(
            db.scalar(
                select(func.count())
                .select_from(HarnessStep)
                .where(HarnessStep.status == "awaiting_approval")
            )
            or 0
        )
    except Exception as exc:  # noqa: BLE001 - an exporter reports, it never raises
        lines.append(f"# harness counters unavailable: {str(exc).strip().splitlines()[0][:120]}")
        lines.append("enzyme_x_harness_ready 0")
        return lines

    for state, count in sorted(state_counts.items()):
        lines.append(f'enzyme_x_harness_runs{{state="{state}"}} {int(count)}')
    lines.append(f"enzyme_x_harness_tool_calls_total {tool_calls}")
    lines.append(f"enzyme_x_harness_approvals_pending {pending}")
    lines.append("enzyme_x_harness_ready 1")
    return lines


__all__ = [
    "ARTEFACT_SUBDIR",
    "approval_queue",
    "artefact_index",
    "harness_health",
    "mcp_status",
    "model_catalogue",
    "pause",
    "prometheus_lines",
    "reject_step",
    "render_run_report",
    "requirements_for",
    "resolve_artefact",
    "run_timeline",
]
