"""Retrospective benchmark persistence (Sprint 6C/§27).

Runs ``simulator.run_benchmark`` and persists one AcquisitionEvaluation
row per (strategy, seed). Inconclusive runs persist nothing (there is
nothing to record) but return their reason verbatim.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.active_learning.simulator import STRATEGIES, run_benchmark
from enzyme_x.database.intelligence_models import AcquisitionEvaluation


def run_and_persist_benchmark(
    session: Session,
    *,
    target_key: str = "tpa_release",
    strategies: tuple[str, ...] = STRATEGIES,
    seeds: tuple[int, ...] = (42, 43, 44),
    rounds: int = 4,
    batch_size: int = 3,
) -> dict[str, Any]:
    result = run_benchmark(
        session,
        target_key=target_key,
        strategies=strategies,
        seeds=seeds,
        rounds=rounds,
        batch_size=batch_size,
    )
    if result["status"] != "completed":
        return result
    config = {
        "target_key": target_key,
        "strategies": list(strategies),
        "seeds": list(seeds),
        "rounds": rounds,
        "batch_size": batch_size,
        "simulator_version": result.get("simulator_version"),
        "protocol": result.get("protocol"),
    }
    benchmark_id = hashlib.sha256(
        json.dumps(
            {**config, "started_at": datetime.now(UTC).isoformat()},
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()[:16]
    rows = []
    for strategy, block in result["strategies"].items():
        if block.get("status") != "completed":
            continue
        for seed_run in block.get("seed_runs", []):
            rows.append(
                AcquisitionEvaluation(
                    benchmark_id=benchmark_id,
                    target_key=target_key,
                    strategy=strategy,
                    seed=int(seed_run["seed"]),
                    status="completed",
                    config=config,
                    curve=seed_run["history"],
                    metrics={
                        "curve_stats": seed_run.get("curve_stats"),
                        "partition": seed_run.get("partition"),
                        "aggregated_final_mae_mean": block.get("final_mae_mean"),
                    },
                    evidence_class="simulation",
                )
            )
    session.add_all(rows)
    session.commit()
    result["benchmark_id"] = benchmark_id
    result["persisted_evaluations"] = len(rows)
    return result


def list_evaluations(
    session: Session,
    *,
    target_key: str | None = None,
    strategy: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    query = session.query(AcquisitionEvaluation).order_by(AcquisitionEvaluation.created_at.desc())
    if target_key:
        query = query.filter(AcquisitionEvaluation.target_key == target_key)
    if strategy:
        query = query.filter(AcquisitionEvaluation.strategy == strategy)
    return [
        {
            "id": row.id,
            "benchmark_id": row.benchmark_id,
            "target_key": row.target_key,
            "strategy": row.strategy,
            "seed": row.seed,
            "status": row.status,
            "final_mae": (row.curve[-1].get("mae") if row.curve else None),
            "curve_points": len(row.curve),
            "evidence_class": row.evidence_class,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in query.limit(limit).all()
    ]
