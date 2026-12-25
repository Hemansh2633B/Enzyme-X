"""Unit tests: sequence clustering + leakage-safe split strategies (Phase 3 §7)."""

from __future__ import annotations

import numpy as np
import pytest

from enzyme_x.prediction.splits.clustering import (
    alignment_identity,
    greedy_clustering,
    kmer_jaccard,
    kmer_set,
)
from enzyme_x.prediction.splits.strategies import (
    make_cv_splits,
    make_holdout_split,
    row_groups,
)

SEQ_A = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPDPTNSRYQQKIKD"
SEQ_B = SEQ_A  # exact duplicate
SEQ_C = "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG"
SEQ_D = SEQ_A[:10] + "W" + SEQ_A[11:]  # 1 substitution: still >=0.9 identity


def test_identical_sequences_cluster_together() -> None:
    result = greedy_clustering({"a": SEQ_A, "b": SEQ_B, "c": SEQ_C}, threshold=0.9)
    assert result["assignments"]["a"] == result["assignments"]["b"]
    assert result["assignments"]["c"] != result["assignments"]["a"]
    assert result["cluster_count"] == 2


def test_near_duplicate_clusters_together() -> None:
    result = greedy_clustering({"a": SEQ_A, "d": SEQ_D}, threshold=0.9)
    assert result["assignments"]["a"] == result["assignments"]["d"]
    assert alignment_identity(SEQ_A, SEQ_D) == pytest.approx(47 / 48, abs=0.01)


def test_kmer_jaccard_basics() -> None:
    assert kmer_jaccard(kmer_set(SEQ_A), kmer_set(SEQ_A)) == 1.0
    assert kmer_jaccard(kmer_set(SEQ_A), kmer_set(SEQ_C)) < 0.1


def _rows() -> list[dict]:
    rows = []
    for i in range(12):
        rows.append(
            {
                "protein_id": f"p{i % 4}",
                "publication_id": f"pub{i % 3}",
            }
        )
    return rows


def test_sequence_cluster_cv_never_straddles_clusters() -> None:
    rows = _rows()
    clusters = {"p0": "c0", "p1": "c1", "p2": "c2", "p3": "c3"}
    groups = row_groups(rows, strategy="sequence_cluster", cluster_assignments=clusters)
    splits, meta = make_cv_splits(len(rows), groups, strategy="sequence_cluster", n_splits=4)
    assert meta["estimable"] and len(splits) == 4
    for train_idx, test_idx in splits:
        train_clusters = {rows[i]["protein_id"] for i in train_idx}
        test_clusters = {rows[i]["protein_id"] for i in test_idx}
        assert train_clusters.isdisjoint(test_clusters)


def test_publication_cv_never_straddles_publications() -> None:
    rows = _rows()
    groups = row_groups(rows, strategy="publication", cluster_assignments={})
    splits, meta = make_cv_splits(len(rows), groups, strategy="publication", n_splits=3)
    assert meta["estimable"]
    for train_idx, test_idx in splits:
        train_pubs = {rows[i]["publication_id"] for i in train_idx}
        test_pubs = {rows[i]["publication_id"] for i in test_idx}
        assert train_pubs.isdisjoint(test_pubs)


def test_combined_strict_groups_link_clusters_and_publications() -> None:
    rows = _rows()
    clusters = {"p0": "c0", "p1": "c0", "p2": "c1", "p3": "c1"}
    groups = row_groups(rows, strategy="combined_strict", cluster_assignments=clusters)
    splits, meta = make_cv_splits(len(rows), groups, strategy="combined_strict", n_splits=2)
    # Everything links through shared publications into one component, so a
    # strict combined CV is honestly not estimable (not silently relaxed).
    assert meta["unique_groups"] == 1
    assert meta["estimable"] is False
    assert splits == []


def test_holdout_split_group_safe() -> None:
    rows = _rows()
    clusters = {f"p{i}": f"c{i}" for i in range(4)}
    groups = row_groups(rows, strategy="sequence_cluster", cluster_assignments=clusters)
    holdout, meta = make_holdout_split(
        len(rows), groups, strategy="sequence_cluster", test_fraction=0.25, seed=7
    )
    assert holdout is not None and meta["estimable"]
    train_idx, test_idx = holdout
    assert {rows[i]["protein_id"] for i in train_idx}.isdisjoint(
        {rows[i]["protein_id"] for i in test_idx}
    )


def test_cv_folds_reduced_when_groups_few() -> None:
    groups = np.array(["a", "a", "b", "b"])
    splits, meta = make_cv_splits(4, groups, strategy="publication", n_splits=5)
    assert meta["adjusted"] is True and meta["n_splits"] == 2 and len(splits) == 2


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(ValueError):
        row_groups(_rows(), strategy="cheating", cluster_assignments={})
