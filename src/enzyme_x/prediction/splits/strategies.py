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

STRATEGIES = ("sequence_cluster", "publication", "combined_strict", "chronological", "random")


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
    if strategy == "chronological":
        # Years as groups; -1 sentinel for unknown publication year (flagged
        # by the leakage audit; never silently treated as a real year).
        return np.array(
            [int(r["publication_year"]) if r.get("publication_year") else -1 for r in rows]
        )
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
    if strategy == "chronological":
        return make_chronological_splits(groups, n_splits=n_splits)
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
    if strategy == "chronological":
        years = np.asarray(groups)
        known = sorted({int(y) for y in years.tolist() if int(y) >= 0})
        if len(known) < 2:
            return None, {
                "strategy": strategy,
                "unique_groups": len(known),
                "estimable": False,
                "reason": "chronological holdout needs >= 2 distinct publication years",
            }
        latest = known[-1]
        test_idx = np.where(years == latest)[0]
        train_idx = np.where(years != latest)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            return None, {
                "strategy": strategy,
                "unique_groups": len(known),
                "estimable": False,
                "reason": "latest-year holdout would be empty on one side",
            }
        return (train_idx, test_idx), {
            "strategy": strategy,
            "unique_groups": len(known),
            "estimable": True,
            "holdout_year": latest,
            "actual_test_fraction": round(len(test_idx) / max(1, n_rows), 4),
            "note": "test fraction is approximate: holdout is the latest publication year",
        }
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


def make_chronological_splits(
    years: np.ndarray,
    *,
    n_splits: int = 5,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Expanding-window chronological CV over publication years.

    Fold k trains on all years < Y_k and tests on year Y_k (only rows with
    a known year participate; unknown-year rows (-1) are excluded from
    every fold and counted in metadata — they are never assigned a year).
    Requires >= 3 distinct known years for a meaningful estimate.
    """
    years = np.asarray(years)
    known_years = sorted({int(y) for y in years.tolist() if int(y) >= 0})
    n_unknown = int((years < 0).sum())
    if len(known_years) < 3:
        return [], {
            "strategy": "chronological",
            "n_splits": 0,
            "unique_groups": len(known_years),
            "adjusted": False,
            "estimable": False,
            "reason": (
                f"chronological CV needs >= 3 distinct publication years "
                f"(found {len(known_years)}); {n_unknown} rows have unknown year"
            ),
            "n_unknown_year_rows": n_unknown,
        }
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for year in known_years[1:]:
        test_idx = np.where(years == year)[0]
        train_idx = np.where((years >= 0) & (years < year))[0]
        if len(train_idx) and len(test_idx):
            splits.append((train_idx, test_idx))
    if len(splits) > n_splits:
        splits = splits[-n_splits:]
    return splits, {
        "strategy": "chronological",
        "n_splits": len(splits),
        "unique_groups": len(known_years),
        "adjusted": len(splits) < len(known_years) - 1,
        "estimable": bool(splits),
        "mode": "expanding_window_by_publication_year",
        "test_years": known_years[1:][-len(splits) :] if splits else [],
        "n_unknown_year_rows": n_unknown,
        "reason": None if splits else "no non-empty chronological fold could be formed",
    }
