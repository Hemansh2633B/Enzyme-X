"""Transparent Pareto multi-objective acquisition (Phase 6).

Instead of collapsing every criterion into one arbitrary weighted sum,
candidates are compared by Pareto dominance over named objectives
(higher = more desirable for every objective here: uncertainty,
disagreement, novelty, scarcity, gap relevance, evidence quality).
Selection walks non-dominated fronts; within a front, candidates are
ordered by a documented crowding proxy (sum of min-max-normalized
objectives, tie-broken by id) so results stay deterministic.

This ranks *research informativeness* only — a Pareto-optimal candidate
is not thereby more likely to degrade PET.
"""

from __future__ import annotations

from typing import Any


def _dominates(a: dict[str, float], b: dict[str, float], keys: list[str]) -> bool:
    return all(a[k] >= b[k] for k in keys) and any(a[k] > b[k] for k in keys)


def pareto_layers(
    objectives: dict[str, dict[str, float]],
    *,
    keys: list[str] | None = None,
) -> list[list[str]]:
    """Return non-dominated layers (front 0 = Pareto-optimal set)."""
    ids = sorted(objectives)
    if not ids:
        return []
    keys = keys or sorted({k for vals in objectives.values() for k in vals})
    remaining = list(ids)
    layers: list[list[str]] = []
    while remaining:
        front = [
            pid
            for pid in remaining
            if not any(
                _dominates(objectives[other], objectives[pid], keys)
                for other in remaining
                if other != pid
            )
        ]
        if not front:  # defensive: dominance cycles cannot occur, but never loop
            front = [remaining[0]]
        layers.append(sorted(front))
        remaining = [pid for pid in remaining if pid not in set(front)]
    return layers


def select_pareto_batch(
    objectives: dict[str, dict[str, float]],
    *,
    batch_size: int,
    keys: list[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Select up to ``batch_size`` ids front-by-front, deterministically.

    Returns ``(selected_ids, details)`` where details records each
    candidate's front rank and the objectives used, for audit display.
    """
    if batch_size < 1 or not objectives:
        return [], {"keys": keys or [], "front_ranks": {}}
    keys = keys or sorted({k for vals in objectives.values() for k in vals})
    # Min-max normalize per objective for the within-front ordering proxy.
    ranges: dict[str, tuple[float, float]] = {}
    for key in keys:
        vals = [float(objectives[pid].get(key, 0.0)) for pid in objectives]
        ranges[key] = (min(vals), max(vals))

    def proxy(pid: str) -> float:
        total = 0.0
        for key in keys:
            lo, hi = ranges[key]
            total += 0.0 if hi == lo else (float(objectives[pid].get(key, 0.0)) - lo) / (hi - lo)
        return total

    layers = pareto_layers(objectives, keys=keys)
    ranks = {pid: rank for rank, layer in enumerate(layers) for pid in layer}
    selected: list[str] = []
    for layer in layers:
        ordered = sorted(layer, key=lambda pid: (-proxy(pid), pid))
        for pid in ordered:
            if len(selected) >= batch_size:
                break
            selected.append(pid)
        if len(selected) >= batch_size:
            break
    return selected, {
        "keys": keys,
        "front_ranks": ranks,
        "front_sizes": [len(layer) for layer in layers],
    }
