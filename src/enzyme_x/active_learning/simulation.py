"""Offline active-learning simulation with true-label reveal (§13).

Historical experiments for one Phase 3 target are split by protein:
initial pool vs hidden pool. Each strategy reveals batches of *hidden
proteins'* true measurements; a fresh model is refit on revealed data and
evaluated on the still-hidden remainder. Predictions are never substituted
for hidden labels. If the historical data are too small the simulation
reports `inconclusive` instead of inventing a benchmark.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from enzyme_x.active_learning.candidates import kmer_set, leader_clusters, sequence_distance
from enzyme_x.database.models import Experiment, Protein
from enzyme_x.prediction.data.units import convert as unit_convert
from enzyme_x.prediction.targets.registry import get_target, map_endpoint

MIN_PROTEINS = 12
MIN_OBSERVATIONS = 20


def _features(protein: Protein, exp: Experiment, dim: int = 256) -> np.ndarray:
    vec = np.zeros(dim, dtype=float)
    for kmer in kmer_set(protein.sequence):
        vec[int(hashlib.sha256(kmer.encode()).hexdigest()[:8], 16) % dim] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    extra = np.array(
        [
            (exp.temperature_c or 0.0) / 100.0,
            (exp.ph or 0.0) / 14.0,
            ((exp.duration_value or 0.0) / 1000.0) if exp.duration_unit else 0.0,
            float(exp.value is not None),
        ]
    )
    return np.concatenate([vec, extra])


def _eligible_rows(
    session: Session, target_key: str
) -> tuple[list[Protein], dict[str, list[tuple[np.ndarray, float]]]]:
    target = get_target(target_key)
    if target is None:
        return [], {}
    proteins = {p.id: p for p in session.query(Protein).all()}
    by_protein: dict[str, list[tuple[np.ndarray, float]]] = {}
    for exp in session.query(Experiment).all():
        if exp.value is None or exp.protein_id not in proteins:
            continue
        mapped, _ = map_endpoint(exp.endpoint, material_category=exp.material_category)
        if mapped is None or mapped.id != target_key:
            continue
        conversion = unit_convert(
            float(exp.value),
            exp.unit,
            expected_dimension=target.dimension,
            expected_canonical_unit=target.canonical_unit,
        )
        if not conversion.ok or conversion.normalized_value is None:
            continue
        protein = proteins[exp.protein_id]
        by_protein.setdefault(protein.id, []).append(
            (_features(protein, exp), float(conversion.normalized_value))
        )
    eligible = [proteins[pid] for pid in sorted(by_protein)]
    return eligible, by_protein


def _fit_predict(
    train_rows: list[tuple[np.ndarray, float]],
    test_rows: list[tuple[np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """RandomForest fit; uncertainty = std across trees. Returns (pred, unc)."""
    from sklearn.ensemble import RandomForestRegressor

    x_train = np.vstack([r[0] for r in train_rows])
    y_train = np.array([r[1] for r in train_rows])
    x_test = np.vstack([r[0] for r in test_rows])
    model = RandomForestRegressor(n_estimators=40, random_state=0, n_jobs=1)
    model.fit(x_train, y_train)
    tree_preds = np.vstack([tree.predict(x_test) for tree in model.estimators_])
    return tree_preds.mean(axis=0), tree_preds.std(axis=0)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_true - y_pred
    return {
        "mae": float(np.mean(np.abs(errors))) if len(errors) else 0.0,
        "rmse": float(np.sqrt(np.mean(errors**2))) if len(errors) else 0.0,
        "n": int(len(errors)),
    }


def _committee_disagreement(
    train_rows: list[tuple[np.ndarray, float]],
    protein_rows: dict[str, list[tuple[np.ndarray, float]]],
    protein_ids: list[str],
) -> dict[str, float]:
    """Std across genuinely different model families (RF / ExtraTrees / Ridge)."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    flat = [(pid, row) for pid in protein_ids for row in protein_rows[pid]]
    if not flat or not train_rows:
        return {}
    x_train = np.vstack([r[0] for r in train_rows])
    y_train = np.array([r[1] for r in train_rows])
    x_test = np.vstack([r[0] for r in flat])
    preds = []
    for est in (
        RandomForestRegressor(n_estimators=40, random_state=0, n_jobs=1),
        ExtraTreesRegressor(n_estimators=40, random_state=0, n_jobs=1),
        Ridge(alpha=1.0),
    ):
        est.fit(x_train, y_train)
        preds.append(np.asarray(est.predict(x_test), dtype=float))
    spread = np.vstack(preds).std(axis=0)
    out: dict[str, float] = {}
    for (pid, _), value in zip(flat, spread, strict=True):
        out[pid] = max(out.get(pid, 0.0), float(value))
    return out


def _protein_uncertainty(
    train_rows: list[tuple[np.ndarray, float]],
    protein_rows: dict[str, list[tuple[np.ndarray, float]]],
    protein_ids: list[str],
) -> dict[str, float]:
    flat = [(pid, row) for pid in protein_ids for row in protein_rows[pid]]
    if not flat:
        return {}
    _, unc = _fit_predict(train_rows, [row for _, row in flat])
    out: dict[str, float] = {}
    for (pid, _), value in zip(flat, unc, strict=True):
        out[pid] = max(out.get(pid, 0.0), float(value))
    return out


def _select_batch(
    strategy: str,
    hidden_ids: list[str],
    *,
    protein_by_id: dict[str, Protein],
    uncertainty: dict[str, float],
    batch_size: int,
    rng: random.Random,
    train_ids: list[str] | None = None,
) -> list[str]:
    if strategy == "random":
        pool = list(hidden_ids)
        rng.shuffle(pool)
        return pool[:batch_size]
    if strategy == "uncertainty":
        return sorted(hidden_ids, key=lambda p: (-uncertainty.get(p, 0.0), p))[:batch_size]
    if strategy == "diversity":
        selected: list[str] = []
        remaining = list(hidden_ids)
        # Start from the candidate farthest from the first protein (deterministic).
        remaining.sort()
        while remaining and len(selected) < batch_size:
            if not selected:
                pick = remaining[0]
            else:
                pick = max(
                    remaining,
                    key=lambda pid: (
                        min(
                            sequence_distance(
                                kmer_set(protein_by_id[pid].sequence),
                                kmer_set(protein_by_id[s].sequence),
                            )
                            for s in selected
                        ),
                        # deterministic tie-break: prefer larger id last in max()
                        pid,
                    ),
                )
                # max() tie handling above is deterministic given sorted input.
            selected.append(pick)
            remaining.remove(pick)
        return selected
    if strategy == "committee":
        # Same ordering key as uncertainty sampling, but the signal is
        # cross-family disagreement (see _committee_disagreement).
        return sorted(hidden_ids, key=lambda p: (-uncertainty.get(p, 0.0), p))[:batch_size]
    if strategy == "pareto":
        from enzyme_x.active_learning.acquisition.pareto import select_pareto_batch

        train_kmers = [kmer_set(protein_by_id[pid].sequence) for pid in (train_ids or [])]
        objectives: dict[str, dict[str, float]] = {}
        for pid in hidden_ids:
            kmers = kmer_set(protein_by_id[pid].sequence)
            novelty = (
                min(sequence_distance(kmers, tk) for tk in train_kmers) if train_kmers else 1.0
            )
            objectives[pid] = {
                "uncertainty": float(uncertainty.get(pid, 0.0)),
                "novelty": float(novelty),
            }
        selected, _details = select_pareto_batch(
            objectives, batch_size=batch_size, keys=["uncertainty", "novelty"]
        )
        return selected
    if strategy == "combined":
        # Uncertainty-first greedy with a diversity penalty (MMR-style).
        picked: list[str] = []
        remaining = sorted(hidden_ids)
        max_unc = max((uncertainty.get(p, 0.0) for p in remaining), default=1.0) or 1.0
        while remaining and len(picked) < batch_size:

            def score(pid: str) -> float:
                value = uncertainty.get(pid, 0.0) / max_unc
                if picked:
                    nearest = min(
                        sequence_distance(
                            kmer_set(protein_by_id[pid].sequence),
                            kmer_set(protein_by_id[s].sequence),
                        )
                        for s in picked
                    )
                    value -= 0.3 * (1.0 - nearest)
                return value

            pick = max(sorted(remaining), key=lambda pid: (score(pid), pid))
            # deterministic: max with (score, pid) prefers larger id on ties;
            # pre-sort keeps behaviour reproducible across runs.
            picked.append(pick)
            remaining.remove(pick)
        return picked
    raise ValueError(f"unknown simulation strategy {strategy!r}")


def run_simulation(
    session: Session,
    *,
    target_key: str = "tpa_release",
    strategies: tuple[str, ...] = ("random", "uncertainty", "diversity", "combined"),
    rounds: int = 4,
    batch_size: int = 3,
    seed: int = 42,
    initial_fraction: float = 0.5,
) -> dict[str, Any]:
    proteins, by_protein = _eligible_rows(session, target_key)
    total_obs = sum(len(v) for v in by_protein.values())
    if len(proteins) < MIN_PROTEINS or total_obs < MIN_OBSERVATIONS:
        return {
            "status": "inconclusive",
            "reason": (
                f"insufficient historical data for {target_key}: "
                f"{len(proteins)} proteins (<{MIN_PROTEINS}), "
                f"{total_obs} observations (<{MIN_OBSERVATIONS})"
            ),
            "target_key": target_key,
            "proteins": len(proteins),
            "observations": total_obs,
            "strategies": {},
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
            "strategies": {},
        }

    protein_by_id = {p.id: p for p in proteins}
    clusters = leader_clusters(proteins)
    rng = random.Random(seed)
    ids = sorted(protein_by_id)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    cut = max(2, int(len(ids) * initial_fraction))
    initial_ids = shuffled[:cut]
    hidden_ids = shuffled[cut:]

    results: dict[str, Any] = {}
    for strategy in strategies:
        s_rng = random.Random(seed)
        revealed = set(initial_ids)
        hidden = list(hidden_ids)
        history: list[dict[str, Any]] = []
        for round_no in range(rounds + 1):
            train_rows = [row for pid in revealed for row in by_protein.get(pid, [])]
            test_flat = [(pid, row) for pid in hidden for row in by_protein.get(pid, [])]
            if not test_flat or not train_rows:
                break
            y_true = np.array([row[1] for _, row in test_flat])
            y_pred, _ = _fit_predict(train_rows, [row for _, row in test_flat])
            m = _metrics(y_true, y_pred)
            revealed_clusters = {clusters[pid] for pid in revealed}
            history.append(
                {
                    "round": round_no,
                    "revealed_proteins": len(revealed),
                    "acquired_observations": sum(
                        len(by_protein[p]) for p in revealed if p not in set(initial_ids)
                    ),
                    "clusters_represented": len(revealed_clusters),
                    **m,
                }
            )
            if round_no == rounds or not hidden:
                break
            if strategy in {"uncertainty", "combined", "pareto"}:
                uncertainties = _protein_uncertainty(train_rows, by_protein, hidden)
            elif strategy == "committee":
                uncertainties = _committee_disagreement(train_rows, by_protein, hidden)
            else:
                uncertainties = {}
            batch = _select_batch(
                strategy,
                hidden,
                protein_by_id=protein_by_id,
                uncertainty=uncertainties,
                batch_size=batch_size,
                rng=s_rng,
                train_ids=sorted(revealed),
            )
            if not batch:
                break
            for pid in batch:
                hidden.remove(pid)
                revealed.add(pid)
        results[strategy] = history

    final: dict[str, dict[str, Any]] = {
        name: (hist[-1] if hist else {}) for name, hist in results.items()
    }
    random_final = final.get("random", {})
    comparison = {}
    for name, vals in final.items():
        comparison[name] = {
            "final_mae": vals.get("mae"),
            "final_rmse": vals.get("rmse"),
            "mae_vs_random": (
                (random_final.get("mae", 0.0) - vals.get("mae", 0.0))
                if vals.get("mae") is not None and random_final.get("mae") is not None
                else None
            ),
        }
    return {
        "status": "completed",
        "target_key": target_key,
        "proteins": len(proteins),
        "observations": total_obs,
        "initial_proteins": len(initial_ids),
        "hidden_proteins": len(hidden_ids),
        "seed": seed,
        "rounds": rounds,
        "batch_size": batch_size,
        "strategies": results,
        "comparison_vs_random": comparison,
        "note": (
            "True labels revealed only per simulated acquisition; predictions "
            "never substitute for hidden labels. Improvement claims require "
            "positive mae_vs_random on this reproducible split."
        ),
    }
