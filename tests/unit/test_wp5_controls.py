"""WP5: the statistics must be able to say "nothing"; the controls must catch a blind pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from enzyme_x.prediction.evaluation.controls import (
    GroupedDesign,
    baseline_predictions,
    cluster_bootstrap_ci,
    grouped_oof_predictions,
    headline_metrics,
    negative_control,
    permutation_test,
    positive_control,
    recovery_by_embedding_dim,
    simulate_grouped_corpus,
)

# A design with enough proteins for the controls to have power (the real corpus is 41 proteins).
SMALL = GroupedDesign(n_proteins=40, n_publications=10, blocks_per_protein=5, embedding_dim=4)


def test_metrics_are_within_block_and_never_pooled_r2() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
    perfect = y.copy()
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    metrics = headline_metrics(y, perfect, groups, k=2)
    assert "pooled_r2" not in metrics and "r2" in metrics
    assert metrics["within_block_spearman"]["value"] == pytest.approx(1.0)
    assert metrics["within_block_kendall"]["value"] == pytest.approx(1.0)
    assert metrics["top_k_hit_rate"]["value"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"]["value"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["blocks"] == 2


def test_a_constant_prediction_cannot_rank_and_says_so() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = headline_metrics(y, np.full(4, 2.5), np.array([0, 0, 0, 0]))
    assert not np.isfinite(metrics["within_block_spearman"]["value"])
    assert metrics["within_block_spearman"]["blocks"] == 0


def test_the_bootstrap_resamples_clusters_not_rows() -> None:
    corpus = simulate_grouped_corpus(design=SMALL, seed=1)
    predictions = grouped_oof_predictions(corpus["features"], corpus["y"], corpus["clusters"])
    ci = cluster_bootstrap_ci(corpus["y"], predictions, corpus["clusters"], n_boot=50, seed=7)
    assert ci["ok"] and ci["lower"] <= ci["upper"]
    assert ci["clusters"] == SMALL.n_proteins
    too_few = cluster_bootstrap_ci(
        corpus["y"][:3], predictions[:3], np.array(["a", "b", "c"]), n_boot=10
    )
    assert too_few["ok"] is False


def test_permuted_labels_are_not_significant_but_a_signal_is() -> None:
    corpus = simulate_grouped_corpus(design=SMALL, signal=0.8, seed=2)
    predictions = grouped_oof_predictions(corpus["features"], corpus["y"], corpus["clusters"])
    real = permutation_test(corpus["y"], predictions, corpus["groups"], n_perm=100, seed=3)
    assert real["ok"] and real["p_value"] < 0.05
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(corpus["y"])
    null = permutation_test(shuffled, predictions, corpus["groups"], n_perm=100, seed=3)
    assert null["ok"] and null["p_value"] > 0.05


def test_baselines_include_the_five_required_comparisons() -> None:
    corpus = simulate_grouped_corpus(design=SMALL, seed=4)
    baselines = baseline_predictions(
        corpus["y"],
        corpus["groups"],
        corpus["clusters"],
        sequence_jaccard=corpus["sequence_jaccard"],
    )
    assert set(baselines) == {
        "global_mean",
        "publication_mean",
        "cluster_mean",
        "shuffled_labels",
        "nearest_neighbour_identity",
    }
    # The cluster baseline is leave-one-out: a singleton cluster has no answer.
    y = np.array([1.0, 2.0, 3.0])
    clusters = np.array(["a", "a", "b"])
    cluster_mean = baseline_predictions(y, np.zeros(3), clusters)["cluster_mean"]
    assert cluster_mean[0] == pytest.approx(2.0)  # other member of its own cluster
    assert np.isnan(cluster_mean[2])  # cannot see its own label


def test_the_positive_control_recovers_a_planted_signal() -> None:
    result = positive_control(design=SMALL, signal=0.6, seed=5, n_perm=100)
    assert result["passed"] is True, result["metrics"]["within_block_spearman"]
    assert result["recovered_within_block_spearman"] > 0
    assert result["permutation"]["p_value"] < 0.05


def test_the_negative_control_finds_nothing() -> None:
    result = negative_control(design=SMALL, seed=5, n_perm=100)
    assert result["passed"] is True, (result["metrics"], result["permutation"])
    assert result["metrics"]["r2"] <= 0


def test_a_pipeline_that_cannot_see_a_planted_signal_is_flagged() -> None:
    # Width far past the number of proteins: the same pipeline must fail the positive control.
    blind = GroupedDesign(n_proteins=24, n_publications=8, blocks_per_protein=4, embedding_dim=64)
    result = positive_control(design=blind, signal=0.6, seed=5, n_perm=100)
    assert result["passed"] is False


def test_recovery_falls_off_with_width() -> None:
    rows = recovery_by_embedding_dim(
        design=GroupedDesign(n_proteins=24, n_publications=8, blocks_per_protein=4),
        embedding_dims=(4, 64),
        seed=6,
        n_seeds=1,
    )
    narrow, wide = rows
    assert narrow["within_block_spearman"] > wide["within_block_spearman"]
    assert narrow["recovered"] is True and wide["recovered"] is False


def test_two_groups_is_the_minimum_for_grouped_cv() -> None:
    with pytest.raises(ValueError, match="at least two groups"):
        grouped_oof_predictions(np.zeros((4, 2)), np.ones(4), np.zeros(4))
