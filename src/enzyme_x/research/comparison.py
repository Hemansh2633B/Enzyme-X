"""Research iteration comparison engine (Sprint 6F, §26).

Compares two iterations and *explicitly separates* genuine scientific
change from changes caused by different dataset versions or evaluation
conditions. Confound flags travel with every delta: a metric that moved
because the dataset changed is labelled as such, never as improvement.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.core.exceptions import NotFoundError
from enzyme_x.database.intelligence_models import AcquisitionRun
from enzyme_x.database.repositories import ResearchRepository
from enzyme_x.database.research_models import ResearchComparison, ResearchIteration


def _flatten_numbers(payload: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            flat = _flatten_numbers(value, f"{prefix}{key}.")
            out.update(flat)
    elif isinstance(payload, (int, float)) and prefix:
        out[prefix.rstrip(".")] = float(payload)
    return out


def compare_iterations(
    session: Session,
    iteration_a_id: str,
    iteration_b_id: str,
    *,
    persist: bool = True,
) -> dict[str, Any]:
    it_a = session.get(ResearchIteration, iteration_a_id)
    it_b = session.get(ResearchIteration, iteration_b_id)
    if it_a is None:
        raise NotFoundError("research_iteration", iteration_a_id)
    if it_b is None:
        raise NotFoundError("research_iteration", iteration_b_id)

    repo = ResearchRepository(session)
    gaps_a = {g.gap_key: g.status for g in repo.gaps_for(it_a.session_id, limit=1000)}
    gaps_b = {g.gap_key: g.status for g in repo.gaps_for(it_b.session_id, limit=1000)}
    newly_resolved = sorted(
        k for k in gaps_a if gaps_a.get(k) != "resolved" and gaps_b.get(k) == "resolved"
    )
    newly_opened = sorted(k for k in gaps_b if k not in gaps_a)

    before_a = _flatten_numbers(it_a.indicators_before)
    after_a = _flatten_numbers(it_a.indicators_after)
    before_b = _flatten_numbers(it_b.indicators_before)
    after_b = _flatten_numbers(it_b.indicators_after)
    metric_deltas: dict[str, Any] = {}
    for key in sorted(set(after_a) & set(after_b)):
        metric_deltas[key] = {
            "iteration_a_after": after_a[key],
            "iteration_b_after": after_b[key],
            "delta_b_minus_a": after_b[key] - after_a[key],
            "dataset_condition_note": (
                "Compare with confound flags below before calling this improvement."
            ),
        }

    # Acquisition runs between the two iterations' creation times.
    def _runs_between(start: Any, end: Any) -> list[AcquisitionRun]:
        if start is None or end is None:
            return []
        return (
            session.query(AcquisitionRun)
            .filter(AcquisitionRun.created_at >= start, AcquisitionRun.created_at <= end)
            .order_by(AcquisitionRun.created_at)
            .all()
        )

    al_runs = _runs_between(it_a.created_at, it_b.ended_at or it_b.created_at)

    # Confound detection: dataset identity recorded in indicators.
    def _dataset_tag(indicators: dict[str, Any]) -> str | None:
        for key in ("dataset_version", "dataset_id", "dataset_checksum"):
            value = indicators.get(key) if isinstance(indicators, dict) else None
            if isinstance(value, str):
                return value
        return None

    tag_a = _dataset_tag(it_a.indicators_after or {}) or _dataset_tag(it_a.indicators_before or {})
    tag_b = _dataset_tag(it_b.indicators_after or {}) or _dataset_tag(it_b.indicators_before or {})
    confounds: list[str] = []
    if tag_a and tag_b and tag_a != tag_b:
        confounds.append(
            f"dataset identity differs between iterations ({tag_a} vs {tag_b}): "
            "metric deltas may reflect dataset change, not research progress"
        )
    if it_a.session_id != it_b.session_id:
        confounds.append("iterations belong to different sessions/objectives")

    comparison = {
        "iteration_a": {"id": it_a.id, "number": it_a.number, "result": it_a.result},
        "iteration_b": {"id": it_b.id, "number": it_b.number, "result": it_b.result},
        "same_session": it_a.session_id == it_b.session_id,
        "metric_deltas": metric_deltas,
        "within_iteration_change": {
            "a": {k: after_a[k] - before_a[k] for k in set(after_a) & set(before_a)},
            "b": {k: after_b[k] - before_b[k] for k in set(after_b) & set(before_b)},
        },
        "knowledge_gaps": {
            "newly_resolved": newly_resolved,
            "newly_opened": newly_opened,
            "open_counts": {
                "at_or_before_a_snapshot": sum(
                    1 for v in gaps_a.values() if v not in {"resolved", "archived"}
                ),
                "current": sum(1 for v in gaps_b.values() if v not in {"resolved", "archived"}),
            },
        },
        "active_learning_runs_between": [
            {
                "run_id": r.id,
                "strategy": r.strategy,
                "target_key": r.target_key,
                "selected_count": r.selected_count,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in al_runs
        ],
        "confounds": confounds,
        "confounded": bool(confounds),
        "scorecards": {"a": it_a.scorecard, "b": it_b.scorecard},
        "compared_at": datetime.now(UTC).isoformat(),
        "note": (
            "Deltas are computational comparisons of recorded indicators. "
            "A confounded comparison must not be read as scientific improvement."
        ),
    }
    if persist:
        row = ResearchComparison(
            session_id=it_a.session_id,
            iteration_a_id=it_a.id,
            iteration_b_id=it_b.id,
            comparison=comparison,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        comparison["comparison_id"] = row.id
    return comparison


def list_comparisons(
    session: Session, *, session_id: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    query = session.query(ResearchComparison).order_by(ResearchComparison.created_at.desc())
    if session_id:
        query = query.filter(ResearchComparison.session_id == session_id)
    return [
        {
            "id": row.id,
            "session_id": row.session_id,
            "iteration_a_id": row.iteration_a_id,
            "iteration_b_id": row.iteration_b_id,
            "confounded": (row.comparison or {}).get("confounded"),
            "confounds": (row.comparison or {}).get("confounds"),
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in query.limit(limit).all()
    ]
