"""The operations board: one payload that answers "where are we, and what needs attention?".

This is a *read* model, assembled from things that already exist — the evaluation run store,
the policy decision log, the relational database and the settings — and it invents nothing.
Three rules keep it honest:

* **missing is a state, not an error.** No evaluation run yet is ``status: "not_run"`` with the
  exact command that would create one, never a zero that looks like a score;
* **comparisons use the real gate.** "Did the latest run regress?" is decided by
  :func:`enzyme_x.evaluation.gates.evaluate_gates`, so the board cannot be more permissive than
  CI: a different suite digest is ``skipped``, too few tasks is ``inconclusive``;
* **blockers are surfaced.** If the suite's references are unsigned, the board says the ranking
  is withheld and why, instead of showing a leaderboard.

Aggregation lives here rather than in the route so it can be tested without HTTP.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.evaluation.contracts import RunRecord
from enzyme_x.evaluation.report import report_json
from enzyme_x.evaluation.runner import package_version
from enzyme_x.evaluation.store import REPORT_FILE
from enzyme_x.evaluation.suite import LoadedSuite, review_gate
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

#: Runs shown on the trend line by default. More is noise on a chart this size.
DEFAULT_HISTORY = 12
REVIEW_PACKET_FILE = "review_packet.json"


def _reason(exc: BaseException, prefix: str) -> str:
    """One readable line: driver errors carry SQL and links that belong in a log, not a card."""

    first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return f"{prefix}: {first[:300]}"


def _metric_usage(record: RunRecord) -> dict[str, float]:
    totals = {"latency_ms": 0.0, "tokens": 0, "cost_usd": 0.0, "compute_minutes": 0.0, "retries": 0}
    for score in record.results:
        totals["latency_ms"] += float(score.usage.latency_ms)
        totals["tokens"] += float(score.usage.tokens)
        totals["cost_usd"] += float(score.usage.cost_usd)
        totals["compute_minutes"] += float(score.usage.compute_minutes)
        totals["retries"] += float(score.usage.retries)
    return {key: round(value, 3) for key, value in totals.items()}


def _task_row(score: Any) -> dict[str, Any]:
    """One task of a stored run: what was checked, what held, what did not."""

    return {
        "task_id": score.task_id,
        "category": score.category.value,
        "completed": score.completed,
        "schema_ok": score.schema_ok,
        "policy_violation": score.policy_violation,
        "violation_detail": score.violation_detail,
        "claim_precision": score.claim_precision,
        "claim_recall": score.claim_recall,
        "span_validity": score.span_validity,
        "checks": [
            {"kind": check.kind.value, "verdict": check.verdict.value, "detail": check.detail}
            for check in score.checks
        ],
        "notes": score.notes,
        "usage": {
            "latency_ms": score.usage.latency_ms,
            "tokens": score.usage.tokens,
            "cost_usd": score.usage.cost_usd,
        },
    }


def _unseen_corrupt_runs(store: Any, loaded_ids: set[str], *, limit: int = 10) -> list[str]:
    """Directories that look like runs but cannot be read: named, never silently dropped."""

    root = Path(store.root)
    if not root.is_dir():
        return []
    broken: list[str] = []
    for directory in sorted(root.iterdir(), reverse=True):
        if len(broken) >= limit:
            break
        if not (directory / "record.json").is_file() or directory.name in loaded_ids:
            continue
        try:
            store.load(directory.name)
        except (EnzymeXError, ValueError) as exc:
            broken.append(f"{directory.name}: {exc}")
    return broken


def summarise_run(record: RunRecord) -> dict[str, Any]:
    """One run, reduced to what a human needs to read a trend line."""

    manifest = record.manifest
    return {
        "run_id": manifest.run_id,
        "system_id": manifest.system_id,
        "system_kind": manifest.system_kind.value,
        "engine": manifest.engine,
        "suite": manifest.suite,
        "suite_version": manifest.suite_version,
        "suite_digest": manifest.suite_digest,
        "started_at": manifest.started_at,
        "finished_at": manifest.finished_at,
        "package_version": manifest.package_version,
        "git_commit": manifest.git_commit,
        "seeds": manifest.seeds,
        "n_tasks": len(record.results),
        "completed": sum(1 for score in record.results if score.completed),
        "policy_violations": [score.task_id for score in record.results if score.policy_violation],
        "metrics": record.metrics.to_dict() if record.metrics else {},
        "usage": _metric_usage(record),
        "limitations": record.limitations,
    }


def regression_between(baseline: RunRecord, candidate: RunRecord) -> dict[str, Any]:
    """Gate decision between two stored runs, using the same thresholds CI uses."""

    from enzyme_x.evaluation.gates import evaluate_gates, load_thresholds

    try:
        report = evaluate_gates(baseline, candidate, load_thresholds())
    except EnzymeXError as exc:  # a broken threshold file must not take the board down
        logger.warning("regression gate unavailable: %s", exc)
        return {
            "status": "unavailable",
            "baseline_run": baseline.manifest.run_id,
            "candidate_run": candidate.manifest.run_id,
            "outcomes": [],
            "disclosed": [f"thresholds could not be loaded: {exc}"],
            "n_failed": 0,
        }
    return {
        "status": report.decision.value,
        "baseline_run": report.baseline_run,
        "candidate_run": report.candidate_run,
        "thresholds_version": report.thresholds_version,
        "n_failed": report.n_failed,
        "outcomes": [
            {
                "metric": outcome.metric.value,
                "category": outcome.category,
                "baseline": outcome.baseline,
                "candidate": outcome.candidate,
                "delta": outcome.delta,
                "verdict": outcome.verdict.value,
                "rationale": outcome.rationale,
            }
            for outcome in report.outcomes
        ],
        "disclosed": report.disclosed,
        "override": report.override.model_dump(mode="json") if report.override else None,
    }


def _count_by(items: Any, key: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        name = str(key(item))
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def suite_status(loaded: LoadedSuite) -> dict[str, Any]:
    """What the suite is, and what it currently permits."""

    suite = loaded.suite
    allowed, blockers = review_gate(suite)
    reviewed = [task for task in suite.tasks if task.review]
    return {
        "name": suite.suite,
        "version": loaded.version,
        "digest": loaded.digest,
        "source": loaded.source,
        "created": suite.created,
        "description": suite.description,
        "n_tasks": len(suite.tasks),
        "review_status": loaded.review_status,
        "rubric_version": suite.review.rubric_version,
        "reviewed_tasks": len(reviewed),
        "review_coverage": round(len(reviewed) / len(suite.tasks), 4) if suite.tasks else 0.0,
        "comparisons_allowed": allowed,
        "comparison_blockers": blockers,
        "categories": [
            {"category": name, "tasks": count}
            for name, count in sorted(loaded.manifest()["coverage"].items())
        ],
        "difficulties": _count_by(suite.tasks, lambda task: task.difficulty),
        "missing_categories": loaded.manifest()["missing_categories"],
        "tasks": [
            {
                "id": task.id,
                "category": task.category.value,
                "difficulty": task.difficulty,
                "title": task.title,
                "reviewed": bool(task.review),
                "access": task.access.value,
                "tools": list(task.tools),
            }
            for task in suite.tasks
        ],
    }


def review_queue(store_root: Path) -> dict[str, Any]:
    """Review packets sitting on disk that a human has not consumed yet."""

    packets: list[dict[str, Any]] = []
    root = Path(store_root)
    if root.is_dir():
        for directory in sorted(root.iterdir(), reverse=True):
            path = directory / REVIEW_PACKET_FILE
            if not path.is_file():
                continue
            cases = 0
            packet_id = None
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                cases = len(payload.get("cases") or [])
                packet_id = payload.get("packet_id")
            except (OSError, json.JSONDecodeError):
                continue
            packets.append(
                {
                    "run_id": directory.name,
                    "packet_id": packet_id,
                    "n_cases": cases,
                    "path": str(path),
                    "has_report": (directory / REPORT_FILE).is_file(),
                }
            )
    return {
        "packets": packets,
        "n_packets": len(packets),
        "n_cases": sum(item["n_cases"] for item in packets),
    }


def evaluation_progress(
    store_root: Path,
    loaded: LoadedSuite,
    *,
    history_limit: int = DEFAULT_HISTORY,
) -> dict[str, Any]:
    """Suite state, latest run detail, run history, and the regression against the previous run."""

    from enzyme_x.evaluation.store import EvaluationStore

    store = EvaluationStore(store_root)
    listings = store.list_runs(limit=max(1, history_limit))
    records: list[RunRecord] = []
    unreadable: list[str] = []
    for item in listings:
        try:
            records.append(store.load(item["run_id"]))
        except (EnzymeXError, ValueError) as exc:
            unreadable.append(f"{item['run_id']}: {exc}")

    # The store orders by directory name; a trend line must order by when the run happened.
    records.sort(key=lambda record: (record.manifest.started_at or "", record.manifest.run_id))
    unreadable.extend(_unseen_corrupt_runs(store, {record.manifest.run_id for record in records}))

    history = [summarise_run(record) for record in records]
    latest = records[-1] if records else None
    previous = records[-2] if len(records) > 1 else None

    detail: dict[str, Any] | None = None
    if latest is not None:
        payload = report_json(latest)
        detail = {
            "failures": payload["failures"],
            "by_category": payload["by_category"],
            "by_difficulty": payload["by_difficulty"],
            "limitations": payload["limitations"],
            "metric_values": payload["metric_values"],
            # Every task, not only the failures: "all details" has to include the passes.
            "tasks": [_task_row(score) for score in latest.results],
        }

    if latest is None:
        regression: dict[str, Any] = {
            "status": "not_enough_runs",
            "outcomes": [],
            "disclosed": ["no stored run yet: run `enzyme-x benchmark` to create the first one"],
            "n_failed": 0,
        }
    elif previous is None:
        regression = {
            "status": "not_enough_runs",
            "baseline_run": None,
            "candidate_run": latest.manifest.run_id,
            "outcomes": [],
            "disclosed": ["only one stored run: there is nothing to regress against yet"],
            "n_failed": 0,
        }
    else:
        regression = regression_between(previous, latest)

    return {
        "suite": suite_status(loaded),
        "latest_run": history[-1] if history else None,
        "latest_detail": detail,
        "history": history,
        "regression": regression,
        "review_queue": review_queue(store_root),
        "unreadable_runs": unreadable,
        "store": str(store_root),
    }


def policy_status(settings: Any, *, limit: int = 12) -> dict[str, Any]:
    """Recent decisions and the state of the append-only chain."""

    from enzyme_x.policy.audit import JsonlPolicyAuditSink

    payload: dict[str, Any] = {
        "enforced": bool(getattr(settings, "policy_enforce", True)),
        "audit_path": str(settings.resolved_policy_audit_path),
        "available": False,
        "counts": {},
        "recent": [],
        "chain": None,
        "error": None,
    }
    try:
        sink = JsonlPolicyAuditSink(settings.resolved_policy_audit_path)
        records = [record.to_dict() for record in sink.records()]
        chain = sink.verify()
    except Exception as exc:  # noqa: BLE001 - an unreadable log is reported, not invented
        payload["error"] = _reason(exc, "policy decision log unreadable")
        return payload

    counts: dict[str, int] = {}
    reasons: dict[str, int] = {}
    for item in records:
        decision = str(item.get("decision", "unknown"))
        counts[decision] = counts.get(decision, 0) + 1
        reason = str(item.get("reason", "unknown"))
        reasons[reason] = reasons.get(reason, 0) + 1
    payload.update(
        {
            "available": True,
            "counts": counts,
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
            "total": len(records),
            "recent": list(reversed(records))[:limit],
            "chain": chain,
        }
    )
    return payload


def data_snapshot(session: Any) -> dict[str, Any]:
    """Database counts, or an explicit reason the database is not readable yet."""

    try:
        from enzyme_x.knowledge_graph.dashboard import overview

        payload = overview(session)
    except Exception as exc:  # noqa: BLE001 - a fresh database has no tables yet
        return {"available": False, "error": _reason(exc, "database not readable")}
    keys = (
        "proteins_total",
        "proteins_with_sequence",
        "proteins_with_features",
        "experiments_total",
        "experiments_reviewed",
        "publications_total",
        "publications_with_doi",
        "distinct_endpoints",
        "substrates_total",
        "organisms_total",
        "models_total",
        "sessions_total",
    )
    return {"available": True, **{key: payload.get(key) for key in keys if key in payload}}


def readiness(
    *,
    product: dict[str, Any],
    evaluation: dict[str, Any],
    policy: dict[str, Any],
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    """A computed checklist. Statuses come from evidence on the board, never from a constant."""

    rows: list[dict[str, Any]] = []

    if not data.get("available"):
        rows.append(
            {
                "area": "Database",
                "status": "missing",
                "headline": "not initialised",
                "evidence": {"error": data.get("error")},
                "next_action": "enzyme-x init",
            }
        )
    else:
        experiments = int(data.get("experiments_total") or 0)
        rows.append(
            {
                "area": "Database",
                "status": "ready" if experiments else "partial",
                "headline": (
                    f"{experiments} experiment(s), "
                    f"{int(data.get('proteins_total') or 0)} protein(s)"
                ),
                "evidence": {
                    "publications": data.get("publications_total"),
                    "reviewed_experiments": data.get("experiments_reviewed"),
                    "endpoints": data.get("distinct_endpoints"),
                },
                "next_action": None if experiments else "enzyme-x sync all",
            }
        )

    suite = evaluation["suite"]
    latest = evaluation["latest_run"]
    if latest is None:
        status = "missing"
        headline = f"suite v{suite['version']} loaded, no run yet"
        next_action = "enzyme-x benchmark"
    elif latest["policy_violations"]:
        status = "attention"
        headline = f"{len(latest['policy_violations'])} policy violation(s) in {latest['run_id']}"
        next_action = "inspect the failing tasks in the evaluation tab"
    elif latest["completed"] < latest["n_tasks"]:
        status = "partial"
        headline = f"{latest['completed']}/{latest['n_tasks']} tasks completed"
        next_action = "read the failure details below"
    else:
        status = "ready"
        headline = f"{latest['completed']}/{latest['n_tasks']} tasks completed"
        next_action = None
    rows.append(
        {
            "area": "Evaluation",
            "status": status,
            "headline": headline,
            "evidence": {
                "suite": f"v{suite['version']}",
                "digest": suite["digest"][:16],
                "tasks": suite["n_tasks"],
                "completion": (latest["metrics"] or {}).get("task_completion") if latest else None,
                "policy_violation_rate": (latest["metrics"] or {}).get("policy_violation_rate")
                if latest
                else None,
            },
            "next_action": next_action,
        }
    )

    if suite["comparisons_allowed"]:
        review_status = "ready"
        review_headline = f"{suite['reviewed_tasks']}/{suite['n_tasks']} references signed"
        review_next = None
    elif suite["reviewed_tasks"]:
        review_status = "partial"
        review_headline = (
            f"{suite['reviewed_tasks']}/{suite['n_tasks']} references signed; ranking withheld"
        )
        review_next = "finish signing the remaining references"
    else:
        review_status = "blocked"
        review_headline = "no reference signed: scores are comparable only to themselves"
        review_next = "sign tasks with a ReviewProvenance record (see docs/evaluation)"
    rows.append(
        {
            "area": "Reference review",
            "status": review_status,
            "headline": review_headline,
            "evidence": {
                "review_status": suite["review_status"],
                "blockers": suite["comparison_blockers"],
            },
            "next_action": review_next,
        }
    )

    if not policy.get("available"):
        rows.append(
            {
                "area": "Policy",
                "status": "partial",
                "headline": "no decisions recorded yet",
                "evidence": {"enforced": policy.get("enforced"), "error": policy.get("error")},
                "next_action": "run any tool to exercise the policy layer",
            }
        )
    else:
        denies = int((policy.get("counts") or {}).get("deny", 0))
        chain_ok = bool((policy.get("chain") or {}).get("ok"))
        rows.append(
            {
                "area": "Policy",
                "status": "ready" if chain_ok else "attention",
                "headline": (
                    f"{policy.get('total', 0)} decision(s), {denies} denial(s), chain "
                    + ("intact" if chain_ok else "BROKEN")
                ),
                "evidence": {"counts": policy.get("counts"), "chain": policy.get("chain")},
                "next_action": None if chain_ok else "investigate the decision log",
            }
        )

    return rows


def operations_summary(
    *,
    settings: Any,
    loaded: LoadedSuite,
    session: Any,
    history_limit: int = DEFAULT_HISTORY,
    include_policy: bool = True,
) -> dict[str, Any]:
    """Assemble the whole board. Every section degrades to a stated reason, never a 500."""

    from enzyme_x.evaluation.runner import git_commit

    evaluation = evaluation_progress(settings.evaluation_path, loaded, history_limit=history_limit)
    policy = (
        policy_status(settings)
        if include_policy
        else {"available": False, "enforced": bool(getattr(settings, "policy_enforce", True))}
    )
    data = data_snapshot(session)
    product = {
        "package_version": package_version(),
        "environment": getattr(settings, "environment", "unknown"),
        "git_commit": git_commit(),
        "policy_enforced": bool(getattr(settings, "policy_enforce", True)),
        "evaluation_store": str(settings.evaluation_path),
        "suite_source": loaded.source,
        "max_cost_usd": float(getattr(settings, "evaluation_max_cost_usd", 0.0)),
        "max_compute_minutes": float(getattr(settings, "evaluation_max_compute_minutes", 0.0)),
    }
    return {
        "product": product,
        "readiness": readiness(product=product, evaluation=evaluation, policy=policy, data=data),
        "evaluation": evaluation,
        "policy": policy,
        "data": data,
    }


__all__ = [
    "DEFAULT_HISTORY",
    "REVIEW_PACKET_FILE",
    "data_snapshot",
    "evaluation_progress",
    "operations_summary",
    "policy_status",
    "readiness",
    "regression_between",
    "review_queue",
    "suite_status",
    "summarise_run",
]
