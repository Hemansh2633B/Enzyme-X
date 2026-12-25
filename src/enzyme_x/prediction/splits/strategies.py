"""Leakage-safe split strategies (Phase 3 §7).

Strategies:
- `sequence_cluster` — GroupKFold over sequence-cluster ids.
- `publication` — GroupKFold over publication ids (unseen-study generalization).
- `combined_strict` — GroupKFold over connected components linking
  sequence clusters + publications (no cluster or publication straddles folds).
- `random` — plain KFold (DIAGNOSTIC ONLY; never the headline result).

All strategies are deterministic given a seed where randomness is involved.
GroupKFold itself is deterministic. Strict holdout uses GroupShuffleSplit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold

from enzyme_x.prediction.splits.clustering import UnionFind

STRATEGIES = ("sequence_cluster", "publication", "combined_strict", "random")


def row_groups(
    rows: list[dict[str, Any]],
    *,
    strategy: str,
    cluster_assignments: dict[str, str],
) -> np.ndarray:
    """Group key per row for a strategy. Rows need protein_id/publication_id."""
    if strategy == "sequence_cluster":
        return np.array([cluster_assignments.get(r["protein_id"], r["protein_id"]) for r in rows])
    if strategy == "publication":
        return np.array([r.get("publication_id") or "unknown_publication" for r in rows])
    if strategy == "combined_strict":
        uf = UnionFind()
        # Nodes are row indices; union rows sharing cluster or publication.
        by_cluster: dict[str, list[int]] = {}
        by_publication: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            cluster = cluster_assignments.get(row["protein_id"], row["protein_id"])
            by_cluster.setdefault(f"cluster:{cluster}", []).append(i)
            publication = row.get("publication_id") or "unknown_publication"
            by_publication.setdefault(f"pub:{publication}", []).append(i)
            uf.find(str(i))
        for mapping in (by_cluster, by_publication):
            for members in mapping.values():
                for other in members[1:]:
                    uf.union(str(members[0]), str(other))
        groups = uf.groups()
        roots = [groups[str(i)] for i in range(len(rows))]
        # Relabel roots deterministically by first appearance.
        labels: dict[str, int] = {}
        out = []
        for root in roots:
            if root not in labels:
                labels[root] = len(labels)
            out.append(labels[root])
        return np.array(out, dtype=object)
    if strategy == "random":
        return np.arange(len(rows))
    raise ValueError(f"unknown split strategy {strategy!r}; expected {STRATEGIES}")


def make_cv_splits(
    n_rows: int,
    groups: np.ndarray,
    *,
    strategy: str,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Return (splits, metadata). Reduces n_splits to group count with notice."""
    indices = np.arange(n_rows)
    unique_groups = len(set(groups.tolist())) if strategy != "random" else n_rows
    if strategy != "random" and unique_groups < 2:
        return [], {
            "strategy": strategy,
            "n_splits": 0,
            "unique_groups": unique_groups,
            "adjusted": False,
            "estimable": False,
            "reason": "fewer than 2 independent groups",
        }
    effective_splits = n_splits
    adjusted = False
    if strategy != "random" and unique_groups < n_splits:
        effective_splits = unique_groups
        adjusted = True
    if effective_splits < 2:
        return [], {
            "strategy": strategy,
            "n_splits": 0,
            "unique_groups": unique_groups,
            "adjusted": adjusted,
            "estimable": False,
            "reason": "fewer than 2 independent groups",
        }
    if strategy == "random":
        splitter = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(indices))
    else:
        splitter = GroupKFold(n_splits=effective_splits)
        splits = list(splitter.split(indices, groups=groups))
    return splits, {
        "strategy": strategy,
        "n_splits": effective_splits,
        "unique_groups": unique_groups,
        "adjusted": adjusted,
        "estimable": True,
    }


def make_holdout_split(
    n_rows: int,
    groups: np.ndarray,
    *,
    strategy: str,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """One group-aware holdout (locked test set candidate)."""
    unique_groups = len(set(groups.tolist()))
    if strategy == "random":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        train_idx, test_idx = next(splitter.split(np.arange(n_rows), groups=groups))
        return (train_idx, test_idx), {
            "strategy": strategy,
            "unique_groups": n_rows,
            "estimable": True,
        }
    if unique_groups < 3:
        return None, {
            "strategy": strategy,
            "unique_groups": unique_groups,
            "estimable": False,
            "reason": "fewer than 3 independent groups for a strict holdout",
        }
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.arange(n_rows), groups=groups))
    return (train_idx, test_idx), {
        "strategy": strategy,
        "unique_groups": unique_groups,
        "estimable": True,
    }
