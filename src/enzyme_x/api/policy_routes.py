"""Read-only operator views of the policy layer.

The engine itself is *not* reachable over HTTP: a client that could post arbitrary
principals and actions could mint "allow" records in the audit log and blur the meaning of
the trail. Callers inside the process make the decisions; these routes only report them.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from enzyme_x.config import Settings, get_settings

router = APIRouter(prefix="/policy", tags=["policy"])


def _settings_dep() -> Settings:
    return get_settings()


@router.get("")
def policy_overview(
    settings: Annotated[Settings, Depends(_settings_dep)],
) -> dict:
    """The rule table in force, the deployment limits and the audit location."""

    from enzyme_x.policy.defaults import PolicyConfig, describe_defaults

    config = PolicyConfig.from_settings(settings)
    payload = describe_defaults(config)
    payload["enforced"] = bool(settings.policy_enforce)
    payload["audit_path"] = str(settings.resolved_policy_audit_path)
    payload["agent_ceiling"] = "internal"
    return payload


@router.get("/decisions")
def policy_decisions(
    settings: Annotated[Settings, Depends(_settings_dep)],
    limit: int = Query(50, ge=1, le=500),
    decision: str | None = Query(None, pattern="^(allow|require_approval|deny)$"),
) -> dict:
    """Recent policy decisions, newest first. Redacted at write time, never rehydrated."""

    from enzyme_x.policy.audit import JsonlPolicyAuditSink

    try:
        sink = JsonlPolicyAuditSink(settings.resolved_policy_audit_path)
        records = list(sink.records())
    except Exception as exc:  # noqa: BLE001 - a broken log is reported, not invented
        raise HTTPException(status_code=503, detail=f"policy audit log unreadable: {exc}") from exc
    items = [record.to_dict() for record in records]
    if decision:
        items = [item for item in items if item.get("decision") == decision]
    items = list(reversed(items))[:limit]
    return {"count": len(items), "items": items}


@router.get("/audit")
def policy_audit(settings: Annotated[Settings, Depends(_settings_dep)]) -> dict:
    """Verify the append-only chain. A broken chain is reported, never repaired silently."""

    from enzyme_x.policy.audit import JsonlPolicyAuditSink

    sink = JsonlPolicyAuditSink(settings.resolved_policy_audit_path)
    return sink.verify()


__all__ = ["router"]
