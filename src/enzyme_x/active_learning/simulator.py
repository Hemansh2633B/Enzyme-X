"""Retrospective active-learning simulator v2 (Sprint 6C, §8–10).

Protocol per run:

1. Historical experimental rows for one endpoint are partitioned into
   three *component-disjoint* sets (union-find over shared sequence
   cluster OR publication — the strictest grouping): labelled initial
   pool, hidden-label query pool, and an independent evaluation set.
2. The acquisition algorithm only ever sees ``CandidateView`` objects
   (features/metadata, **no labels**). Labels live in
   ``HiddenLabelStore`` and are revealed solely for selected proteins.
3. Each round: fit on revealed rows → score query views → select a
   batch → reveal those labels → evaluate on the untouched evaluation
   set (MAE/RMSE/Spearman).
4. Multiple seeds; learning-curve AUC, improvement per observation,
   label efficiency, cluster coverage, publication diversity and cost
   are aggregated with between-seed variation.

Hidden-label isolation is proven by test: mutating every hidden label
and re-running a selection round yields byte-identical selections.
Nothing here relaxes eligibility: too little data → ``inconclusive``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from enzyme_x.active_learning.acquisition.pareto import select_pareto_batch
from enzyme_x.active_learning.acquisition.strategies import (
    candidate_cost,
    cost_aware_score,
    expected_improvement,
)
from enzyme_x.active_learning.candidates import kmer_set, leader_clusters, sequence_distance
from enzyme_x.active_learning.simulation import MIN_OBSERVATIONS, MIN_PROTEINS, _eligible_rows

SIMULATOR_VERSION = "2.0.0"


@dataclass(frozen=True)
class CandidateView:
    """Label-free view of a query candidate. This is ALL acquisition sees."""

    protein_id: str
    kmers: frozenset[str]
    cluster_id: int
    publication_ids: tuple[str, ...]
    n_observations_known: int  # count only; values stay hidden
    has_embedding: bool
    has_structure: bool


@dataclass
class HiddenLabelStore:
    """Simulation truth. Never passed to acquisition functions."""

    labels: dict[str, list[tuple[np.ndarray, float]]] = field(default_factory=dict)

    def reveal(self, protein_ids: list[str]) -> list[tuple[np.ndarray, float]]:
        rows: list[tuple[np.ndarray, float]] = []
        for pid in protein_ids:
            rows.extend(self.labels.get(pid, []))
        return rows

    def checksum(self) -> str:
        material = "|".join(f"{pid}:{len(self.labels[pid])}" for pid in sorted(self.labels))
        return hashlib.sha256(material.encode()).hexdigest()


def _components(
    protein_ids: list[str],
    clusters: dict[str, int],
    publications_by_protein: dict[str, set[str]],
) -> list[list[str]]:
    """Union-find components over shared cluster or publication."""
    parent = {pid: pid for pid in protein_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_cluster: dict[int, list[str]] = {}
    by_pub: dict[str, list[str]] = {}
    for pid in protein_ids:
        by_cluster.setdefault(clusters[pid], []).append(pid)
        for pub in publications_by_protein.get(pid, set()):
            by_pub.setdefault(pub, []).append(pid)
    for group in (*by_cluster.values(), *by_pub.values()):
        for pid in group[1:]:
            union(group[0], pid)
    comps: dict[str, list[str]] = {}
    for pid in protein_ids:
        comps.setdefault(find(pid), []).append(pid)
    return [sorted(v) for v in comps.values()]


def _partition(
    protein_ids: list[str],
    components: list[list[str]],
    *,
    obs_by_protein: dict[str, int],
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Split components into (initial, query, evaluation), deterministically."""
    rng = random.Random(seed)
    comps = [list(c) for c in components]
    rng.shuffle(comps)
    total_obs = sum(obs_by_protein[p] for p in protein_ids)
    eval_target = max(4, int(0.2 * total_obs))
    evaluation: list[str] = []
    eval_obs = 0
    for comp in comps:
        if eval_obs >= eval_target and evaluation:
            break
        evaluation.extend(comp)
        eval_obs += sum(obs_by_protein[p] for p in comp)
    rest = [p for comp in comps if not set(comp) & set(evaluation) for p in comp]
    rng.shuffle(rest)
    cut = max(2, len(rest) // 2) if len(rest) >= 4 else len(rest) // 2
    cut = min(cut, len(rest))
    initial, query = sorted(rest[:cut]), sorted(rest[cut:])
    return initial, query, sorted(evaluation)


def _fit_predict_unc(
    train_rows: list[tuple[np.ndarray, float]],
    test_rows: list[tuple[np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import RandomForestRegressor

    x_train = np.vstack([r[0] for r in train_rows])
    y_train = np.array([r[1] for r in train_rows])
    x_test = np.vstack([r[0] for r in test_rows])
    model = RandomForestRegressor(n_estimators=40, random_state=0, n_jobs=1)
    model.fit(x_train, y_train)
    tree_preds = np.vstack([tree.predict(x_test) for tree in model.estimators_])
    return tree_preds.mean(axis=0), tree_preds.std(axis=0)


def _committee_spread(
    train_rows: list[tuple[np.ndarray, float]],
    test_rows: list[tuple[np.ndarray, float]],
) -> np.ndarray:
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    x_train = np.vstack([r[0] for r in train_rows])
    y_train = np.array([r[1] for r in train_rows])
    x_test = np.vstack([r[0] for r in test_rows])
    preds = []
    for est in (
        RandomForestRegressor(n_estimators=40, random_state=0, n_jobs=1),
        ExtraTreesRegressor(n_estimators=40, random_state=0, n_jobs=1),
        Ridge(alpha=1.0),
    ):
        est.fit(x_train, y_train)
        preds.append(np.asarray(est.predict(x_test), dtype=float))
    return np.vstack(preds).std(axis=0)


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None

    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v)
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        return r

    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    errors = y_true - y_pred
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "spearman": _spearman(y_true, y_pred),
        "n": int(len(errors)),
    }


def _signals(
    train_rows: list[tuple[np.ndarray, float]],
    *,
    revealed_views: list[CandidateView],
    query_views: list[CandidateView],
    test_rows_by_protein: dict[str, list[tuple[np.ndarray, float]]],
) -> dict[str, Any]:
    """Label-free acquisition signals for query views (train data only).

    Predictions/uncertainty come from models fit on revealed rows; the
    hidden labels are accessed ONLY to build the feature matrix rows
    (X), never y. Returns per-protein signal dicts.
    """
    flat = [(v.protein_id, row) for v in query_views for row in test_rows_by_protein[v.protein_id]]
    if not flat or not train_rows:
        return {}
    x_rows = [row for _, row in flat]
    mean_pred, unc = _fit_predict_unc(train_rows, x_rows)
    committee = _committee_spread(train_rows, x_rows)
    revealed_kmers = [v.kmers for v in revealed_views]
    revealed_clusters: dict[int, int] = {}
    for v in revealed_views:
        revealed_clusters[v.cluster_id] = revealed_clusters.get(v.cluster_id, 0) + 1
    best_observed = max(y for _x, y in train_rows)
    out: dict[str, Any] = {}
    for view in query_views:
        rows_idx = [i for i, (pid, _r) in enumerate(flat) if pid == view.protein_id]
        novelty = (
            min(sequence_distance(view.kmers, rk) for rk in revealed_kmers)
            if revealed_kmers and view.kmers
            else 1.0
        )
        out[view.protein_id] = {
            "prediction": float(np.mean([mean_pred[i] for i in rows_idx])),
            "uncertainty": float(max(unc[i] for i in rows_idx)),
            "committee": float(max(committee[i] for i in rows_idx)),
            "novelty": float(novelty),
            "scarcity": 1.0 / (1.0 + revealed_clusters.get(view.cluster_id, 0)),
            "best_observed_revealed": float(best_observed),
        }
    return out


def _simulate_cost(view: CandidateView) -> float:
    """Relative simulator cost units (documented cost model)."""
    fake = {
        "embedding_models": ["cached"] if view.has_embedding else [],
        "structure_count": 1 if view.has_structure else 0,
        "_prediction": 0.0,
    }
    return float(candidate_cost(fake)["total_cost_units"])


def select_batch(
    strategy: str,
    views: list[CandidateView],
    signals: dict[str, dict[str, float]],
    *,
    batch_size: int,
    seed: int,
) -> list[str]:
    """Pick the next batch from label-free views + signals only.

    This function signature is the isolation boundary: it cannot see
    labels even in principle. Identical (views, signals, seed) =>
    identical selection.
    """
    if strategy == "random":
        rng = random.Random(seed)
        pool = sorted(v.protein_id for v in views)
        rng.shuffle(pool)
        return pool[:batch_size]
    if strategy == "uncertainty":
        ordered = sorted(views, key=lambda v: (-signals[v.protein_id]["uncertainty"], v.protein_id))
        return [v.protein_id for v in ordered[:batch_size]]
    if strategy == "committee":
        ordered = sorted(views, key=lambda v: (-signals[v.protein_id]["committee"], v.protein_id))
        return [v.protein_id for v in ordered[:batch_size]]
    if strategy == "knowledge_gap":

        def gap_score(v: CandidateView) -> float:
            s = signals[v.protein_id]
            return 0.6 * s["novelty"] + 0.4 * s["scarcity"]

        ordered = sorted(views, key=lambda v: (-gap_score(v), v.protein_id))
        return [v.protein_id for v in ordered[:batch_size]]
    if strategy == "expected_improvement":

        def ei(v: CandidateView) -> float:
            s = signals[v.protein_id]
            return expected_improvement(
                s["prediction"],
                s["uncertainty"],
                best_observed=s["best_observed_revealed"],
                maximize=True,
            )

        ordered = sorted(views, key=lambda v: (-ei(v), v.protein_id))
        return [v.protein_id for v in ordered[:batch_size]]
    if strategy == "cost_aware":

        def ca(v: CandidateView) -> float:
            s = signals[v.protein_id]
            informativeness = s["uncertainty"] + s["committee"] + s["novelty"]
            return cost_aware_score(informativeness, _simulate_cost(v))

        ordered = sorted(views, key=lambda v: (-ca(v), v.protein_id))
        return [v.protein_id for v in ordered[:batch_size]]
    if strategy == "diversity":
        selected: list[CandidateView] = []
        remaining = sorted(views, key=lambda v: v.protein_id)
        while remaining and len(selected) < batch_size:
            if not selected:
                pick = remaining[0]
            else:
                pick = max(
                    remaining,
                    key=lambda v: (
                        min(sequence_distance(v.kmers, s.kmers) for s in selected),
                        v.protein_id,
                    ),
                )
            selected.append(pick)
            remaining.remove(pick)
        return [v.protein_id for v in selected]
    if strategy == "pareto":
        objectives = {
            v.protein_id: {
                "uncertainty": signals[v.protein_id]["uncertainty"],
                "novelty": signals[v.protein_id]["novelty"],
                "committee": signals[v.protein_id]["committee"],
            }
            for v in views
        }
        pareto_selected, _d = select_pareto_batch(
            objectives, batch_size=batch_size, keys=["uncertainty", "novelty", "committee"]
        )
        return pareto_selected
    if strategy == "combined":
        # Uncertainty-first greedy with diversity penalty (MMR-style),
        # mirroring the production combined strategy's shape.
        picked: list[CandidateView] = []
        remaining = sorted(views, key=lambda v: v.protein_id)
        max_unc = max((signals[v.protein_id]["uncertainty"] for v in remaining), default=1.0) or 1.0
        while remaining and len(picked) < batch_size:

            def score(v: CandidateView) -> float:
                value = signals[v.protein_id]["uncertainty"] / max_unc
                if picked:
                    nearest = min(sequence_distance(v.kmers, s.kmers) for s in picked)
                    value -= 0.3 * (1.0 - nearest)
                return value

            pick = max(remaining, key=lambda v: (score(v), v.protein_id))
            picked.append(pick)
            remaining.remove(pick)
        return [v.protein_id for v in picked]
    raise ValueError(f"unknown simulator strategy {strategy!r}")


STRATEGIES = (
    "random",
    "uncertainty",
    "diversity",
    "committee",
    "knowledge_gap",
    "expected_improvement",
    "cost_aware",
    "combined",
    "pareto",
)


def _learning_curve_stats(history: list[dict[str, Any]]) -> dict[str, Any]:
    """AUC / improvement-per-observation / label-efficiency from a curve."""
    if len(history) < 2:
        return {
            "auc_mae_normalized": None,
            "improvement_per_observation": None,
            "label_efficiency_90": None,
        }
    xs = [float(h["acquired_observations"]) for h in history]
    ys = [float(h["mae"]) for h in history]
    # Trapezoid AUC of MAE vs acquired observations, normalized by span.
    area = 0.0
    for i in range(1, len(xs)):
        area += (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1]) / 2.0
    span = max(xs[-1] - xs[0], 1.0)
    initial, final = ys[0], ys[-1]
    total_gain = initial - final
    efficiency = None
    if total_gain > 0:
        target_mae = initial - 0.9 * total_gain
        for i in range(1, len(ys)):
            if ys[i] <= target_mae:
                # Linear interpolation of the crossing point.
                if ys[i - 1] == ys[i]:
                    efficiency = xs[i]
                else:
                    frac = (ys[i - 1] - target_mae) / (ys[i - 1] - ys[i])
                    efficiency = xs[i - 1] + frac * (xs[i] - xs[i - 1])
                break
    return {
        "auc_mae_normalized": area / span,
        "improvement_per_observation": (total_gain / max(xs[-1] - xs[0], 1.0))
        if xs[-1] > xs[0]
        else None,
        "label_efficiency_90": efficiency,
        "initial_mae": initial,
        "final_mae": final,
    }


def _run_one_seed(
    *,
    strategy: str,
    seed: int,
    proteins_by_id: dict[str, Any],
    by_protein: dict[str, list[tuple[np.ndarray, float]]],
    publications_by_protein: dict[str, set[str]],
    clusters: dict[str, int],
    rounds: int,
    batch_size: int,
) -> dict[str, Any]:
    protein_ids = sorted(by_protein)
    components = _components(protein_ids, clusters, publications_by_protein)
    obs_by_protein = {pid: len(by_protein[pid]) for pid in protein_ids}
    initial_ids, query_ids, eval_ids = _partition(
        protein_ids, components, obs_by_protein=obs_by_protein, seed=seed
    )
    if not initial_ids or not query_ids or not eval_ids:
        return {"status": "inconclusive", "reason": "partition degenerate", "history": []}

    def view_of(pid: str) -> CandidateView:
        protein = proteins_by_id[pid]
        return CandidateView(
            protein_id=pid,
            kmers=kmer_set(protein.sequence),
            cluster_id=int(clusters[pid]),
            publication_ids=tuple(sorted(publications_by_protein.get(pid, set()))),
            n_observations_known=len(by_protein[pid]),
            has_embedding=bool(protein.sequence),
            has_structure=False,
        )

    store = HiddenLabelStore(labels={pid: by_protein[pid] for pid in query_ids})
    revealed: list[str] = list(initial_ids)
    hidden_views: dict[str, CandidateView] = {pid: view_of(pid) for pid in query_ids}
    eval_rows = [row for pid in eval_ids for row in by_protein[pid]]
    y_eval = np.array([y for _x, y in eval_rows])
    x_eval = [x for x, _y in eval_rows]
    all_clusters = {clusters[p] for p in protein_ids}
    history: list[dict[str, Any]] = []
    spent_cost = 0.0
    for round_no in range(rounds + 1):
        train_rows = [row for pid in revealed for row in by_protein[pid]]
        y_pred, _unc = _fit_predict_unc(train_rows, [(x, 0.0) for x in x_eval])
        m = _metrics(y_eval, y_pred)
        revealed_pubs = set()
        for pid in revealed:
            revealed_pubs |= publications_by_protein.get(pid, set())
        history.append(
            {
                "round": round_no,
                "acquired_observations": sum(
                    len(by_protein[p]) for p in revealed if p not in set(initial_ids)
                ),
                "acquired_protein_ids": sorted(p for p in revealed if p not in set(initial_ids)),
                "revealed_proteins": len(revealed),
                "clusters_represented": len({clusters[p] for p in revealed}),
                "cluster_coverage": len({clusters[p] for p in revealed})
                / max(len(all_clusters), 1),
                "publications_represented": len(revealed_pubs),
                "cumulative_cost_units": round(spent_cost, 3),
                "mean_uncertainty_on_revealed_model": None,
                **m,
            }
        )
        if round_no == rounds or not hidden_views:
            break
        revealed_views = [view_of(pid) for pid in revealed]
        query_views = list(hidden_views.values())
        signals = _signals(
            train_rows,
            revealed_views=revealed_views,
            query_views=query_views,
            test_rows_by_protein={pid: by_protein[pid] for pid in hidden_views},
        )
        history[-1]["mean_uncertainty_on_revealed_model"] = (
            float(np.mean([signals[v.protein_id]["uncertainty"] for v in query_views]))
            if query_views
            else None
        )
        batch = select_batch(
            strategy, query_views, signals, batch_size=batch_size, seed=seed * 1000 + round_no
        )
        if not batch:
            break
        for pid in batch:
            spent_cost += _simulate_cost(hidden_views[pid])
            revealed.append(pid)
            del hidden_views[pid]
        _ = store.reveal(batch)  # labels enter training only via selection
    return {
        "status": "completed",
        "seed": seed,
        "history": history,
        "curve_stats": _learning_curve_stats(history),
        "partition": {
            "initial_proteins": len(initial_ids),
            "query_proteins": len(query_ids),
            "evaluation_proteins": len(eval_ids),
            "hidden_label_checksum": store.checksum(),
        },
    }


def run_benchmark(
    session: Session,
    *,
    target_key: str = "tpa_release",
    strategies: tuple[str, ...] = STRATEGIES,
    seeds: tuple[int, ...] = (42, 43, 44),
    rounds: int = 4,
    batch_size: int = 3,
) -> dict[str, Any]:
    """Multi-seed retrospective benchmark with independent evaluation set."""
    proteins, by_protein = _eligible_rows(session, target_key)
    total_obs = sum(len(v) for v in by_protein.values())
    proteins_by_id = {p.id: p for p in proteins}
    # Publication provenance per protein (from experiments in DB).
    from enzyme_x.database.models import Experiment

    publications_by_protein: dict[str, set[str]] = {}
    for exp in session.query(Experiment).all():
        if exp.protein_id in proteins_by_id and exp.publication_id:
            publications_by_protein.setdefault(exp.protein_id, set()).add(str(exp.publication_id))
    clusters = leader_clusters(proteins)
    protein_ids = sorted(by_protein)
    components = _components(protein_ids, clusters, publications_by_protein) if protein_ids else []

    reasons = []
    if len(proteins) < MIN_PROTEINS:
        reasons.append(f"{len(proteins)} proteins (<{MIN_PROTEINS})")
    if total_obs < MIN_OBSERVATIONS:
        reasons.append(f"{total_obs} observations (<{MIN_OBSERVATIONS})")
    if len(components) < 3:
        reasons.append(
            f"{len(components)} independent components (<3 needed for eval/initial/query)"
        )
    if reasons:
        return {
            "status": "inconclusive",
            "reason": "insufficient historical data: " + "; ".join(reasons),
            "target_key": target_key,
            "proteins": len(proteins),
            "observations": total_obs,
            "components": len(components),
            "strategies": {},
            "simulator_version": SIMULATOR_VERSION,
        }
    try:
        import sklearn  # noqa: F401
    except ImportError:
        return {
            "status": "inconclusive",
            "reason": "scikit-learn not installed (prediction extra required)",
            "target_key": target_key,
            "proteins": len(proteins),
            "observations": total_obs,
            "components": len(components),
            "strategies": {},
            "simulator_version": SIMULATOR_VERSION,
        }

    per_strategy: dict[str, Any] = {}
    for strategy in strategies:
        seed_runs = []
        for seed in seeds:
            seed_runs.append(
                _run_one_seed(
                    strategy=strategy,
                    seed=seed,
                    proteins_by_id=proteins_by_id,
                    by_protein=by_protein,
                    publications_by_protein=publications_by_protein,
                    clusters=clusters,
                    rounds=rounds,
                    batch_size=batch_size,
                )
            )
        completed = [r for r in seed_runs if r.get("status") == "completed"]
        if not completed:
            per_strategy[strategy] = {"status": "inconclusive", "seed_runs": seed_runs}
            continue
        # Aggregate curves by round across seeds (mean/std).
        max_rounds = max(len(r["history"]) for r in completed)
        aggregated: list[dict[str, Any]] = []
        for rnd in range(max_rounds):
            rows = [r["history"][rnd] for r in completed if len(r["history"]) > rnd]
            agg: dict[str, Any] = {"round": rnd}
            for metric in ("mae", "rmse", "spearman", "cluster_coverage", "cumulative_cost_units"):
                vals = [float(row[metric]) for row in rows if row.get(metric) is not None]
                agg[f"{metric}_mean"] = float(np.mean(vals)) if vals else None
                agg[f"{metric}_std"] = float(np.std(vals)) if vals else None
            agg["acquired_observations"] = rows[0]["acquired_observations"] if rows else None
            aggregated.append(agg)
        finals = [r["history"][-1] for r in completed]
        stats = [r["curve_stats"] for r in completed]

        def _agg(key: str, _stats: list[dict[str, Any]] = stats) -> float | None:
            vals = [float(s[key]) for s in _stats if s.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        per_strategy[strategy] = {
            "status": "completed",
            "n_seeds": len(completed),
            "curve": aggregated,
            "final_mae_mean": float(np.mean([f["mae"] for f in finals])),
            "final_mae_std": float(np.std([f["mae"] for f in finals])),
            "final_rmse_mean": float(np.mean([f["rmse"] for f in finals])),
            "auc_mae_normalized_mean": _agg("auc_mae_normalized"),
            "improvement_per_observation_mean": _agg("improvement_per_observation"),
            "label_efficiency_90_mean": _agg("label_efficiency_90"),
            "seed_runs": [
                {
                    "seed": r["seed"],
                    "history": r["history"],
                    "curve_stats": r["curve_stats"],
                    "partition": r["partition"],
                }
                for r in completed
            ],
        }

    random_block = per_strategy.get("random", {})
    comparison = {}
    for name, block in per_strategy.items():
        if block.get("status") != "completed":
            comparison[name] = {"status": "inconclusive"}
            continue
        entry: dict[str, Any] = {
            "final_mae_mean": block["final_mae_mean"],
            "auc_mae_normalized_mean": block["auc_mae_normalized_mean"],
        }
        if random_block.get("status") == "completed":
            entry["final_mae_vs_random"] = random_block["final_mae_mean"] - block["final_mae_mean"]
            if (
                block["auc_mae_normalized_mean"] is not None
                and random_block["auc_mae_normalized_mean"] is not None
            ):
                entry["auc_vs_random"] = (
                    random_block["auc_mae_normalized_mean"] - block["auc_mae_normalized_mean"]
                )
        comparison[name] = entry

    return {
        "status": "completed",
        "target_key": target_key,
        "proteins": len(proteins),
        "observations": total_obs,
        "components": len(components),
        "seeds": list(seeds),
        "rounds": rounds,
        "batch_size": batch_size,
        "strategies": per_strategy,
        "comparison_vs_random": comparison,
        "simulator_version": SIMULATOR_VERSION,
        "protocol": {
            "partition": "component-disjoint (sequence cluster OR publication union-find)",
            "evaluation": "independent evaluation set, never queried; metrics on it only",
            "hidden_labels": (
                "acquisition receives label-free CandidateViews; "
                "labels revealed only for selected proteins"
            ),
            "model": "RandomForestRegressor(40 trees) refit per round on revealed rows",
        },
        "note": (
            "Retrospective simulation over historical experimental measurements. "
            "Gains are claimed only relative to the random baseline on the same "
            "seeds/partitions; see per-seed curves."
        ),
    }
