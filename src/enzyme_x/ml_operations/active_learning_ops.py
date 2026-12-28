"""Active-learning operations: retrospective benchmarks, strategy comparison, priorities.

Three rules shape this module:

* a benchmark is a **retrospective simulation** over already-observed labels, and it
  says so on every outcome;
* the simulation keeps its hidden labels in `HiddenLabelStore` — the selection policy
  never sees them, and the persisted rows hold only aggregate curve effects;
* a prioritisation run writes *proposals*; it does not write experiments, change
  labels, or schedule anything.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from enzyme_x.active_learning.benchmark import list_evaluations, run_and_persist_benchmark
from enzyme_x.active_learning.service import recommend, run_summary
from enzyme_x.active_learning.simulator import SIMULATOR_VERSION
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.semantics import (
    DataProvenance,
)

RETROSPECTIVE_NOTE = (
    "Retrospective simulation: candidates were selected from already-measured records and "
    "their labels were revealed only inside the simulator to score the curve. This measures "
    "the simulated value of the strategy, not the outcome of new experiments."
)
MIN_STRATEGY_SEEDS = 2


def _stats(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    mean = sum(clean) / len(clean)
    spread = (sum((value - mean) ** 2 for value in clean) / len(clean)) ** 0.5
    return {
        "n": len(clean),
        "mean": mean,
        "std": spread,
        "min": min(clean),
        "max": max(clean),
    }


def retrospective_benchmark(
    session: Any,
    *,
    target_key: str = "tpa_release",
    strategies: Sequence[str] | None = None,
    seeds: Sequence[int] = (42, 43, 44),
    rounds: int = 4,
    batch_size: int = 3,
) -> OperationOutcome:
    """Run and persist a retrospective active-learning benchmark."""
    try:
        result = run_and_persist_benchmark(
            session,
            target_key=target_key,
            strategies=tuple(strategies) if strategies else _default_strategies(),
            seeds=tuple(int(seed) for seed in seeds),
            rounds=int(rounds),
            batch_size=int(batch_size),
        )
    except EnzymeXError as exc:
        return unavailable(
            "active_learning.benchmark",
            f"the benchmark could not run: {exc}",
            hints=["inspect the candidate pool and measured observations for this target"],
            parameters={"target_key": target_key},
        )
    if result.get("status") != "completed":
        return unavailable(
            "active_learning.benchmark",
            "the benchmark is inconclusive on this data: "
            f"{result.get('reason') or result.get('notes') or result.get('status')}",
            hints=[
                "retrospective simulation needs enough proteins, observations and independent "
                "components before a strategy can be compared"
            ],
            parameters={
                "target_key": target_key,
                "rounds": int(rounds),
                "batch_size": int(batch_size),
            },
        )
    return outcome(
        "active_learning.benchmark",
        result={
            "target_key": target_key,
            "benchmark_id": result.get("benchmark_id"),
            "simulator_version": result.get("simulator_version", SIMULATOR_VERSION),
            "protocol": result.get("protocol"),
            "strategies": result.get("strategies"),
            "persisted_evaluations": result.get("persisted_evaluations"),
            "hidden_label_isolation": True,
            "selection_log_persisted": True,
            "data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value,
            "provenance_note": RETROSPECTIVE_NOTE,
        },
        status=OperationStatus.OK,
        warnings=[
            "this is a simulation over known labels; it cannot show that a strategy finds "
            "better enzymes in the lab",
            "hidden labels stay inside the simulator during selection; only aggregate curve "
            "effects are persisted",
        ],
        parameters={
            "target_key": target_key,
            "rounds": int(rounds),
            "batch_size": int(batch_size),
            "seeds": list(seeds),
        },
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[str(result.get("benchmark_id") or "")],
        limitations=[
            RETROSPECTIVE_NOTE,
            "the result is only as representative as the historical pool it simulates over",
        ],
        provenance={
            "data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value,
            "benchmark_id": result.get("benchmark_id"),
            "simulator_version": result.get("simulator_version", SIMULATOR_VERSION),
        },
    )


def _default_strategies() -> tuple[str, ...]:
    from enzyme_x.active_learning.benchmark import STRATEGIES

    return tuple(STRATEGIES)


def compare_acquisition_strategies(
    session: Any,
    *,
    target_key: str | None = None,
    benchmark_id: str | None = None,
    limit: int = 200,
) -> OperationOutcome:
    """Aggregate persisted simulations per strategy, with dispersion and seed counts."""
    rows = list_evaluations(session, target_key=target_key, limit=limit)
    if benchmark_id:
        rows = [row for row in rows if row.get("benchmark_id") == benchmark_id]
    if not rows:
        return unavailable(
            "active_learning.compare",
            "no retrospective simulations are recorded for this selection",
            hints=["run the benchmark first; comparison reads persisted evaluations"],
            parameters={"target_key": target_key, "benchmark_id": benchmark_id},
        )
    per_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        per_strategy[str(row.get("strategy"))].append(row)
    comparison: dict[str, Any] = {}
    for strategy, items in sorted(per_strategy.items()):
        final_maes = [
            float(item["final_mae"]) for item in items if item.get("final_mae") is not None
        ]
        seeds = sorted({int(item["seed"]) for item in items if item.get("seed") is not None})
        comparison[strategy] = {
            "n_evaluations": len(items),
            "seeds": seeds,
            "n_seeds": len(seeds),
            "final_mae": _stats(final_maes),
            "benchmark_ids": sorted({str(item.get("benchmark_id")) for item in items}),
        }
    ranked = sorted(
        (
            (strategy, block["final_mae"]["mean"])
            for strategy, block in comparison.items()
            if block["final_mae"]["mean"] is not None
        ),
        key=lambda pair: pair[1],
    )
    warnings: list[str] = []
    for strategy, block in comparison.items():
        if block["n_seeds"] < MIN_STRATEGY_SEEDS:
            warnings.append(
                f"strategy {strategy!r} has {block['n_seeds']} seed(s); a ranking across "
                f"strategies needs at least {MIN_STRATEGY_SEEDS}"
            )
    if len(ranked) > 1:
        best = comparison[ranked[0][0]]["final_mae"]
        second = comparison[ranked[1][0]]["final_mae"]
        if (
            best["mean"] is not None
            and second["mean"] is not None
            and best["std"] is not None
            and second["std"] is not None
            and abs(second["mean"] - best["mean"]) < max(best["std"], second["std"])
        ):
            warnings.append(
                "the top two strategies are within one standard deviation of each other; "
                "the ordering is not resolved by this evidence"
            )
    resolvable = len(ranked) > 1 and all(
        block["n_seeds"] >= MIN_STRATEGY_SEEDS for block in comparison.values()
    )
    return outcome(
        "active_learning.compare",
        result={
            "target_key": target_key,
            "benchmark_id": benchmark_id,
            "strategies": comparison,
            "ranking": [
                {"strategy": strategy, "mean_final_mae": mean} for strategy, mean in ranked
            ],
            "preferred_strategy": ranked[0][0] if ranked and resolvable else None,
            "ranking_resolved": resolvable,
            "evidence_class": "simulation",
            "data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value,
            "provenance_note": RETROSPECTIVE_NOTE,
        },
        status=OperationStatus.OK if resolvable else OperationStatus.PARTIAL,
        warnings=warnings,
        parameters={"target_key": target_key, "benchmark_id": benchmark_id, "limit": limit},
        claim_class=ClaimClass.MODEL_PREDICTION,
        limitations=[
            RETROSPECTIVE_NOTE,
            "final MAE on the simulated evaluation partition is not a prospective hit rate",
            "a strategy that wins by a fraction of a MAE point may be losing on diversity or cost",
        ],
        provenance={
            "data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value,
            "n_evaluations": len(rows),
        },
    )


def prioritise_next_measurements(
    session: Any,
    settings: Any,
    *,
    target_key: str | None = None,
    strategy: str = "combined",
    batch_size: int = 10,
    seed: int = 42,
    substrate_abbreviation: str | None = None,
    enzyme_family: str | None = None,
    cost_budget: float | None = None,
    max_per_cluster: int | None = None,
) -> OperationOutcome:
    """Propose the next measurements to make; never writes an experiment."""
    try:
        run = recommend(
            session,
            settings,
            target_key=target_key,
            strategy=strategy,
            batch_size=int(batch_size),
            seed=int(seed),
            substrate_abbreviation=substrate_abbreviation,
            enzyme_family=enzyme_family,
            cost_budget=cost_budget,
            max_per_cluster=max_per_cluster,
            actor="ml_operations",
        )
    except EnzymeXError as exc:
        return unavailable(
            "active_learning.prioritise",
            f"no prioritisation could be produced: {exc}",
            hints=["the candidate pool may be empty for this filter combination"],
            parameters={"target_key": target_key, "strategy": strategy},
        )
    summary = run_summary(session, run.id)
    candidates = summary.get("candidates") or []
    selected = [item for item in candidates if item.get("selected")]
    if not candidates:
        return unavailable(
            "active_learning.prioritise",
            "the acquisition run produced no candidates",
            parameters={"run_id": run.id, "target_key": target_key},
        )
    return outcome(
        "active_learning.prioritise",
        result={
            "run_id": run.id,
            "target_key": run.target_key,
            "strategy": run.strategy,
            "candidate_count": run.candidate_count,
            "selected_count": run.selected_count,
            "pool_checksum": run.pool_checksum,
            "result_checksum": run.result_checksum,
            "config": run.config,
            "summary": run.summary,
            "proposals": selected,
            "candidates": candidates[:50],
            "writes_experiments": False,
            "changes_labels": False,
            "data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value,
            "provenance_note": (
                "Rankings come from model scores and remaining uncertainty over unmeasured "
                "candidates. They are proposals for an operator to accept or reject."
            ),
        },
        status=OperationStatus.OK,
        warnings=(
            ["no candidate passed selection under this strategy; loosen the filters"]
            if not selected
            else []
        ),
        parameters={
            "target_key": target_key,
            "strategy": strategy,
            "batch_size": int(batch_size),
            "seed": int(seed),
            "substrate_abbreviation": substrate_abbreviation,
            "enzyme_family": enzyme_family,
            "cost_budget": cost_budget,
            "max_per_cluster": max_per_cluster,
        },
        claim_class=ClaimClass.MODEL_PREDICTION,
        source_ids=[str(run.id)],
        checksums={
            "pool_checksum": str(run.pool_checksum or ""),
            "result_checksum": str(run.result_checksum or ""),
        },
        limitations=[
            "a proposal is not a measurement; the predicted release is a model output",
            "selection depends on the model and the pool checksum recorded here",
            "no experiment, sample or label is created by this operation",
        ],
        provenance={
            "data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value,
            "pool_checksum": run.pool_checksum,
            "strategy": run.strategy,
        },
    )


def acquisition_history(session: Any, *, limit: int = 20) -> OperationOutcome:
    """Recent acquisition runs, as recorded (no recomputation)."""
    from enzyme_x.database.intelligence_models import AcquisitionRun

    rows = (
        session.query(AcquisitionRun).order_by(AcquisitionRun.created_at.desc()).limit(limit).all()
    )
    return outcome(
        "active_learning.history",
        result={
            "runs": [
                {
                    "run_id": run.id,
                    "target_key": run.target_key,
                    "strategy": run.strategy,
                    "candidate_count": run.candidate_count,
                    "selected_count": run.selected_count,
                    "pool_checksum": run.pool_checksum,
                    "result_checksum": run.result_checksum,
                    "created_at": run.created_at.isoformat() if run.created_at else None,
                }
                for run in rows
            ],
            "count": len(rows),
        },
        status=OperationStatus.OK if rows else OperationStatus.PARTIAL,
        warnings=[] if rows else ["no acquisition runs are recorded yet"],
        parameters={"limit": limit},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        limitations=["recorded rankings are historical; the model behind them may have changed"],
        provenance={"data_provenance": DataProvenance.RETROSPECTIVE_SIMULATION.value},
    )


def evaluation_rows_by_benchmark(session: Any, *, limit: int = 50) -> Mapping[str, Any]:
    rows = list_evaluations(session, limit=limit)
    grouped: dict[str, int] = defaultdict(int)
    for row in rows:
        grouped[str(row.get("benchmark_id"))] += 1
    return dict(grouped)


__all__ = [
    "MIN_STRATEGY_SEEDS",
    "RETROSPECTIVE_NOTE",
    "acquisition_history",
    "compare_acquisition_strategies",
    "evaluation_rows_by_benchmark",
    "prioritise_next_measurements",
    "retrospective_benchmark",
]
