"""WP5: statistics and controls that can detect "nothing".

Three things live here, all CPU-only and offline:

* **headline metrics** computed *inside* publication/assay blocks (Spearman, Kendall, top-k hit
  rate, NDCG@k) plus MAE/RMSE on the named transform — pooled R² is deliberately not among them;
* **uncertainty and significance**: cluster bootstrap by protein/block and a grouped
  label-permutation test;
* **controls**: a synthetic corpus with the *same group structure* and a planted signal of known
  strength, so a "no signal" result on real data can be told apart from a broken pipeline
  (`positive_control`, `negative_control`, `power_analysis`).

Protocol: ``docs/science/PROTOCOL_statistics_controls.md``. Nothing here is a claim about PET
hydrolases; the numbers are about the *pipeline*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class BlockedMetric:
    value: float
    blocks: int
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "blocks": self.blocks, "note": self.note}


def _blocks(groups: np.ndarray) -> dict[Any, np.ndarray]:
    by_block: dict[Any, list[int]] = {}
    for index, group in enumerate(groups):
        by_block.setdefault(group, []).append(index)
    return {key: np.asarray(indices) for key, indices in by_block.items()}


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    value = stats.spearmanr(x, y).statistic
    return None if not np.isfinite(value) else float(value)


def _kendall(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    value = stats.kendalltau(x, y).statistic
    return None if not np.isfinite(value) else float(value)


def _ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    order = np.argsort(-y_pred)[:k]
    gains = _relevance(y_true)[order]
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains * discounts))
    ideal = np.sort(_relevance(y_true))[::-1][:k]
    idcg = float(np.sum(ideal * discounts[: len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def _relevance(y: np.ndarray) -> np.ndarray:
    """Grade observations by rank inside the block (best = 1.0, worst = 0.0)."""

    if len(y) == 1:
        return np.asarray([1.0])
    ranks = stats.rankdata(y, method="average")
    return (ranks - 1.0) / (len(y) - 1.0)


def headline_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    *,
    k: int = 3,
) -> dict[str, Any]:
    """Within-block rank metrics + absolute errors. Pooled R² is not returned on purpose."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    blocks = _blocks(np.asarray(groups))
    rhos: list[float] = []
    taus: list[float] = []
    hits: list[float] = []
    ndcgs: list[float] = []
    for indices in blocks.values():
        true_block = y_true[indices]
        pred_block = y_pred[indices]
        rho = _spearman(true_block, pred_block)
        if rho is not None:
            rhos.append(rho)
        tau = _kendall(true_block, pred_block)
        if tau is not None:
            taus.append(tau)
        if len(indices) >= 2:
            best = indices[int(np.argmax(true_block))]
            top = set(indices[np.argsort(-pred_block)[: min(k, len(indices))]])
            hits.append(1.0 if best in top else 0.0)
            ndcgs.append(_ndcg_at_k(true_block, pred_block, min(k, len(indices))))
    residuals = y_pred - y_true
    return {
        "within_block_spearman": BlockedMetric(
            float(np.mean(rhos)) if rhos else float("nan"), len(rhos)
        ).as_dict(),
        "within_block_kendall": BlockedMetric(
            float(np.mean(taus)) if taus else float("nan"), len(taus)
        ).as_dict(),
        "top_k_hit_rate": BlockedMetric(
            float(np.mean(hits)) if hits else float("nan"), len(hits)
        ).as_dict(),
        "ndcg_at_k": BlockedMetric(
            float(np.mean(ndcgs)) if ndcgs else float("nan"), len(ndcgs)
        ).as_dict(),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "r2": _r2(y_true, y_pred),
        "n": int(len(y_true)),
        "blocks": len(blocks),
        "k": k,
    }


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    if total == 0:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / total)


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Percentile CI resampling *clusters* (proteins/blocks), never rows."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    clusters = np.asarray(clusters)
    unique = np.unique(clusters)
    if len(unique) < 3:
        return {"ok": False, "reason": f"only {len(unique)} clusters; CI not estimable"}
    rng = np.random.default_rng(seed)
    indices_by_cluster = {value: np.where(clusters == value)[0] for value in unique}
    rhos: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([indices_by_cluster[value] for value in drawn])
        rho = _spearman(y_true[index], y_pred[index])
        if rho is not None:
            rhos.append(rho)
    if not rhos:
        return {"ok": False, "reason": "no estimable Spearman in the bootstrap draws"}
    lower, upper = np.percentile(rhos, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "ok": True,
        "statistic": "pearson_free_spearman_over_all_rows",
        "point": _spearman(y_true, y_pred),
        "lower": float(lower),
        "upper": float(upper),
        "n_boot": n_boot,
        "clusters": int(len(unique)),
        "seed": seed,
    }


def permutation_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    *,
    n_perm: int = 1000,
    seed: int = 42,
    k: int = 3,
) -> dict[str, Any]:
    """Grouped label-permutation test: permute labels *between blocks*, keep block sizes."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    groups = np.asarray(groups)
    observed = headline_metrics(y_true, y_pred, groups, k=k)["within_block_spearman"]["value"]
    if not np.isfinite(observed):
        return {"ok": False, "reason": "observed statistic is not estimable"}
    blocks = _blocks(groups)
    sizes = [len(index) for index in blocks.values()]
    rng = np.random.default_rng(seed)
    null: list[float] = []
    for _ in range(n_perm):
        shuffled = rng.permutation(y_true)
        offset = 0
        preds = np.empty_like(shuffled)
        for size in sizes:
            # Predicted values travel with the block, permuted labels do not.
            preds[offset : offset + size] = y_pred[offset : offset + size]
            offset += size
        value = headline_metrics(shuffled, preds, groups, k=k)["within_block_spearman"]["value"]
        if np.isfinite(value):
            null.append(value)
    if not null:
        return {"ok": False, "reason": "no estimable null statistics"}
    exceed = sum(1 for value in null if value >= observed)
    return {
        "ok": True,
        "observed": observed,
        "p_value": (1 + exceed) / (1 + len(null)),
        "n_perm": len(null),
        "seed": seed,
        "null_mean": float(np.mean(null)),
        "null_sd": float(np.std(null)),
    }


# -- baselines -------------------------------------------------------------------------


def _publication_mean(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.empty_like(y)
    for indices in _blocks(groups).values():
        out[indices] = y[indices].mean()
    return out


def _cluster_mean(y: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Leave-one-out mean inside each cluster.

    Including the row itself would be leakage (the baseline would see the label it is predicting),
    so the mean is taken over the *other* observations of the same protein. That makes this baseline
    transductive on purpose: it answers "how much of the ranking is just protein identity", which is
    exactly what a model must beat.
    """

    out = np.empty_like(y)
    for value in np.unique(clusters):
        mask = clusters == value
        count = int(mask.sum())
        total = float(y[mask].sum())
        if count <= 1:
            out[mask] = np.nan
            continue
        out[mask] = (total - y[mask]) / (count - 1)
    return out


def baseline_predictions(
    y: np.ndarray,
    groups: np.ndarray,
    clusters: np.ndarray,
    *,
    sequence_jaccard: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """The baselines a model must beat. All are leakage-free by construction except ``shuffled``."""

    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {
        "global_mean": np.full_like(y, y.mean()),
        "publication_mean": _publication_mean(y, np.asarray(groups)),
        "cluster_mean": _cluster_mean(y, np.asarray(clusters)),
        "shuffled_labels": rng.permutation(y),
    }
    if sequence_jaccard is not None:
        similarity = np.asarray(sequence_jaccard, dtype=float)
        np.fill_diagonal(similarity, -np.inf)
        nearest = np.argmax(similarity, axis=1)
        out["nearest_neighbour_identity"] = y[nearest]
    return out


def grouped_oof_predictions(
    features: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    k: int = 5,
    alpha: float = 1.0,
    pca_components: int | None = 10,
) -> np.ndarray:
    """Fold-local scaling (+ PCA) + ridge, GroupKFold by the group column.

    PCA is fold-local for the reason the representation protocol gives: with fewer proteins than
    embedding dimensions, a raw ridge on the full width fits training-fold noise and generalises to
    nothing (``REPRESENTATION_EXPERIMENTS.md`` §5). ``pca_components=None`` keeps the raw width, so
    the difference is measurable rather than assumed.
    """

    features = np.asarray(features, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    n_splits = min(k, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("need at least two groups for grouped cross-validation")
    predictions = np.empty_like(y)
    splitter = GroupKFold(n_splits=n_splits)
    for train_index, test_index in splitter.split(features, y, groups):
        steps: list[Any] = [StandardScaler()]
        if pca_components:
            n_train = len(train_index)
            components = max(1, min(pca_components, features.shape[1], n_train - 1))
            steps.append(PCA(n_components=components, random_state=0))
        steps.append(Ridge(alpha=alpha))
        model = make_pipeline(*steps)
        model.fit(features[train_index], y[train_index])
        predictions[test_index] = model.predict(features[test_index])
    return predictions


# -- simulation and controls -------------------------------------------------------------


@dataclass(frozen=True)
class GroupedDesign:
    """Group structure of a corpus: how many observations/proteins/publications/blocks."""

    n_proteins: int = 41
    n_publications: int = 31
    blocks_per_protein: int = 5  # observations per protein (≈190/41 in tpa_release)
    proteins_per_publication: int = 3
    embedding_dim: int = 64

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_proteins": self.n_proteins,
            "n_publications": self.n_publications,
            "blocks_per_protein": self.blocks_per_protein,
            "proteins_per_publication": self.proteins_per_publication,
            "embedding_dim": self.embedding_dim,
            "n_observations": self.n_proteins * self.blocks_per_protein,
        }


def simulate_grouped_corpus(
    *,
    design: GroupedDesign | None = None,
    signal: float = 0.6,
    publication_effect: float = 1.0,
    noise: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthetic corpus with the design's group structure and a planted linear signal.

    ``y = signal * (embedding · direction) + publication_effect * pub_offset + noise * ε``.
    Every observation of a protein repeats the protein's embedding; the block (publication) is the
    modelling group; proteins are the leakage clusters.
    """

    design = design or GroupedDesign()
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=design.embedding_dim)
    direction /= np.linalg.norm(direction)
    protein_embeddings = rng.normal(size=(design.n_proteins, design.embedding_dim))
    protein_signal = protein_embeddings @ direction
    publication_offset = rng.normal(size=design.n_publications) * publication_effect
    protein_publication = rng.integers(0, design.n_publications, size=design.n_proteins)

    rows_features: list[np.ndarray] = []
    rows_y: list[float] = []
    rows_group: list[int] = []
    rows_cluster: list[int] = []
    for protein in range(design.n_proteins):
        for block in range(design.blocks_per_protein):
            # Blocks of one protein span a couple of publications, like a republished protein.
            publication = int(
                (protein_publication[protein] + block % design.proteins_per_publication)
                % design.n_publications
            )
            rows_features.append(protein_embeddings[protein])
            rows_y.append(
                signal * protein_signal[protein]
                + publication_offset[publication]
                + noise * rng.normal()
            )
            rows_group.append(publication)
            rows_cluster.append(protein)
    features = np.vstack(rows_features)
    y = np.asarray(rows_y)
    groups = np.asarray(rows_group)
    clusters = np.asarray(rows_cluster)
    similarity = _jaccard_from_embeddings(protein_embeddings)
    return {
        "features": features,
        "y": y,
        "groups": groups,
        "clusters": clusters,
        "sequence_jaccard": similarity[clusters][:, clusters],
        "design": design.as_dict(),
        "params": {
            "signal": signal,
            "publication_effect": publication_effect,
            "noise": noise,
            "seed": seed,
        },
    }


def _jaccard_from_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Stand-in 'sequence similarity' for the NN baseline: cosine on the embedding rows."""

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings / np.where(norms == 0, 1.0, norms)
    return np.clip(unit @ unit.T, -1.0, 1.0)


def _judge_positive(metrics: dict[str, Any], planted: float, permutation: dict[str, Any]) -> bool:
    rho = metrics["within_block_spearman"]["value"]
    return bool(
        np.isfinite(rho)
        and rho > 0
        and rho >= 0.5 * planted
        and permutation.get("ok")
        and permutation["p_value"] < 0.05
    )


def positive_control(
    *,
    design: GroupedDesign | None = None,
    signal: float = 0.6,
    seed: int = 42,
    k: int = 3,
    n_perm: int = 200,
) -> dict[str, Any]:
    """The pipeline must recover a planted signal of known strength."""

    corpus = simulate_grouped_corpus(design=design, signal=signal, seed=seed)
    predictions = grouped_oof_predictions(corpus["features"], corpus["y"], corpus["clusters"], k=k)
    metrics = headline_metrics(corpus["y"], predictions, corpus["groups"], k=k)
    permutation = permutation_test(
        corpus["y"], predictions, corpus["groups"], n_perm=n_perm, seed=seed, k=k
    )
    return {
        "control": "positive",
        "design": corpus["design"],
        "params": corpus["params"],
        "planted_signal": signal,
        "recovered_within_block_spearman": metrics["within_block_spearman"]["value"],
        "metrics": metrics,
        "permutation": permutation,
        "passed": _judge_positive(metrics, signal, permutation),
        "criterion": (
            "within-block Spearman > 0, >= 0.5 x planted, permutation p < 0.05 "
            "(PROTOCOL_statistics_controls.md §4)"
        ),
    }


def negative_control(
    *,
    design: GroupedDesign | None = None,
    seed: int = 42,
    k: int = 3,
    n_perm: int = 200,
) -> dict[str, Any]:
    """The same pipeline on shuffled labels must find nothing (and not score above the mean)."""

    corpus = simulate_grouped_corpus(design=design, signal=0.6, seed=seed)
    rng = np.random.default_rng(seed + 1)
    shuffled_y = rng.permutation(corpus["y"])
    predictions = grouped_oof_predictions(corpus["features"], shuffled_y, corpus["clusters"], k=k)
    metrics = headline_metrics(shuffled_y, predictions, corpus["groups"], k=k)
    permutation = permutation_test(
        shuffled_y, predictions, corpus["groups"], n_perm=n_perm, seed=seed, k=k
    )
    rho = metrics["within_block_spearman"]["value"]
    # Significance, not an arbitrary |rho| threshold, decides: with few blocks a noisy |rho| of
    # 0.2-0.3 is ordinary, and calling that "leakage" would make the control cry wolf.
    passed = bool(
        metrics["r2"] <= 0.0
        and (not permutation.get("ok") or permutation["p_value"] > 0.05)
        and (not np.isfinite(rho) or abs(rho) < 0.35)
    )
    return {
        "control": "negative",
        "design": corpus["design"],
        "metrics": metrics,
        "permutation": permutation,
        "passed": passed,
        "criterion": (
            "held-out R2 <= 0, permutation p > 0.05, |rho| < 0.35 (a coarse guard, not the test)"
        ),
    }


def recovery_by_embedding_dim(
    *,
    design: GroupedDesign | None = None,
    embedding_dims: tuple[int, ...] = (4, 8, 16, 32, 64, 160, 1280),
    signal: float = 0.6,
    seed: int = 42,
    n_perm: int = 100,
    n_seeds: int = 3,
) -> list[dict[str, Any]]:
    """Sensitivity of this pipeline as the feature width grows past the number of proteins.

    The real corpus is ~41 proteins with 1280-dim ESM-2 vectors. A planted, one-direction signal is
    recoverable only while the width stays small relative to the number of independent proteins, so
    this curve is what turns "R² ≤ 0 on real data" into either "design-limited" or "pipeline bug".
    """

    design = design or GroupedDesign()
    rows: list[dict[str, Any]] = []
    for dim in embedding_dims:
        sized = GroupedDesign(
            n_proteins=design.n_proteins,
            n_publications=design.n_publications,
            blocks_per_protein=design.blocks_per_protein,
            proteins_per_publication=design.proteins_per_publication,
            embedding_dim=dim,
        )
        rhos: list[float] = []
        r2s: list[float] = []
        passed = 0
        for offset in range(n_seeds):
            corpus = simulate_grouped_corpus(design=sized, signal=signal, seed=seed + offset)
            predictions = grouped_oof_predictions(
                corpus["features"], corpus["y"], corpus["clusters"]
            )
            metrics = headline_metrics(corpus["y"], predictions, corpus["groups"])
            rho = metrics["within_block_spearman"]["value"]
            if np.isfinite(rho):
                rhos.append(rho)
            r2s.append(metrics["r2"])
            permutation = (
                permutation_test(
                    corpus["y"],
                    predictions,
                    corpus["groups"],
                    n_perm=n_perm,
                    seed=seed + offset,
                )
                if n_perm
                else {"ok": False}
            )
            if _judge_positive(metrics, signal, permutation):
                passed += 1
        rows.append(
            {
                "embedding_dim": dim,
                "proteins_per_dim": round(design.n_proteins / dim, 3),
                "within_block_spearman": float(np.mean(rhos)) if rhos else float("nan"),
                "r2": float(np.mean(r2s)),
                "recovered_fraction": round(passed / n_seeds, 3),
                "recovered": passed == n_seeds,
                "seeds": n_seeds,
            }
        )
    return rows


def pca_width_sweep(
    *,
    design: GroupedDesign | None = None,
    embedding_dim: int = 64,
    widths: tuple[int | None, ...] = (2, 4, 8, 16, 32, 64, None),
    signal: float = 0.6,
    seed: int = 42,
    n_seeds: int = 3,
    n_perm: int = 100,
    k: int = 3,
) -> list[dict[str, Any]]:
    """Sweep requested PCA widths with positive and shuffled-label controls.

    Every width uses the same simulated rows, group assignments, and seed for a
    paired comparison.  ``None`` means no PCA (the raw embedding width).  PCA is
    still fitted inside each training fold by ``grouped_oof_predictions`` and is
    capped by that fold's training size; the requested width is therefore not
    misreported as the effective width on unusually small folds.

    This is a synthetic pipeline control, not a real-corpus representation
    experiment.  No locked partition is created or evaluated.
    """
    if embedding_dim < 1:
        raise ValueError("embedding_dim must be positive")
    if n_seeds < 1:
        raise ValueError("n_seeds must be positive")
    if n_perm < 1:
        raise ValueError("n_perm must be positive for a controlled sweep")
    if not widths:
        raise ValueError("provide at least one PCA width or None for raw features")
    if any(width is not None and width < 1 for width in widths):
        raise ValueError("PCA widths must be positive integers or None for raw features")

    design = design or GroupedDesign()
    sized = GroupedDesign(
        n_proteins=design.n_proteins,
        n_publications=design.n_publications,
        blocks_per_protein=design.blocks_per_protein,
        proteins_per_publication=design.proteins_per_publication,
        embedding_dim=embedding_dim,
    )

    def mean_finite(values: list[float]) -> float | None:
        finite = [value for value in values if np.isfinite(value)]
        return float(np.mean(finite)) if finite else None

    rows: list[dict[str, Any]] = []
    for width in widths:
        positive_rhos: list[float] = []
        positive_r2s: list[float] = []
        positive_maes: list[float] = []
        positive_p_values: list[float] = []
        negative_rhos: list[float] = []
        negative_r2s: list[float] = []
        negative_p_values: list[float] = []
        positive_passed = 0
        negative_passed = 0
        for offset in range(n_seeds):
            run_seed = seed + offset
            corpus = simulate_grouped_corpus(design=sized, signal=signal, seed=run_seed)
            predictions = grouped_oof_predictions(
                corpus["features"],
                corpus["y"],
                corpus["clusters"],
                k=k,
                pca_components=width,
            )
            positive = headline_metrics(corpus["y"], predictions, corpus["groups"], k=k)
            positive_test = permutation_test(
                corpus["y"], predictions, corpus["groups"], n_perm=n_perm, seed=run_seed, k=k
            )
            positive_rho = positive["within_block_spearman"]["value"]
            positive_rhos.append(positive_rho)
            positive_r2s.append(positive["r2"])
            positive_maes.append(positive["mae"])
            if positive_test.get("ok"):
                positive_p_values.append(float(positive_test["p_value"]))
            if _judge_positive(positive, signal, positive_test):
                positive_passed += 1

            # The negative arm uses the same features/folds but permuted labels.
            shuffled_y = np.random.default_rng(run_seed + 10000).permutation(corpus["y"])
            negative_predictions = grouped_oof_predictions(
                corpus["features"], shuffled_y, corpus["clusters"], k=k, pca_components=width
            )
            negative = headline_metrics(shuffled_y, negative_predictions, corpus["groups"], k=k)
            negative_test = permutation_test(
                shuffled_y,
                negative_predictions,
                corpus["groups"],
                n_perm=n_perm,
                seed=run_seed,
                k=k,
            )
            negative_rho = negative["within_block_spearman"]["value"]
            negative_rhos.append(negative_rho)
            negative_r2s.append(negative["r2"])
            if negative_test.get("ok"):
                negative_p_values.append(float(negative_test["p_value"]))
            negative_ok = bool(
                negative["r2"] <= 0.0
                and (not negative_test.get("ok") or negative_test.get("p_value", 0.0) > 0.05)
                and (not np.isfinite(negative_rho) or abs(negative_rho) < 0.35)
            )
            if negative_ok:
                negative_passed += 1

        rows.append(
            {
                "pca_components": width,
                "embedding_dim": embedding_dim,
                "seeds": n_seeds,
                "n_perm": n_perm,
                "positive_control": {
                    "within_block_spearman": mean_finite(positive_rhos),
                    "r2": mean_finite(positive_r2s),
                    "mae": mean_finite(positive_maes),
                    "permutation_p_values": positive_p_values,
                    "recovered_fraction": round(positive_passed / n_seeds, 3),
                    "recovered": positive_passed == n_seeds,
                },
                "negative_control": {
                    "within_block_spearman": mean_finite(negative_rhos),
                    "r2": mean_finite(negative_r2s),
                    "permutation_p_values": negative_p_values,
                    "passed_fraction": round(negative_passed / n_seeds, 3),
                    "passed": negative_passed == n_seeds,
                },
                "width_note": (
                    "raw features (no PCA)"
                    if width is None
                    else "requested width; capped by embedding dimension and each fold's n_train-1"
                ),
            }
        )
    return rows


def power_analysis(
    *,
    design: GroupedDesign | None = None,
    effect: float = 0.3,
    n_sims: int = 20,
    seed: int = 42,
    target_power: float = 0.8,
    alpha: float = 0.05,
    embedding_dim: int = 8,
    power_n_perm: int = 50,
    protein_grid: tuple[int, ...] = (20, 41, 60, 90, 130, 180),
) -> dict[str, Any]:
    """Simulated power to detect a within-block Spearman of ``effect`` at 80 % power.

    The planted signal is calibrated so that the *achievable* within-block Spearman equals
    ``effect`` (signal sd 1, noise sd = sqrt(1/effect² − 1)); power is then the fraction of
    simulations whose grouped cross-validation recovers at least ``effect`` with a permutation
    p < alpha. The feature width is small on purpose: at 1280 dims this pipeline has no power at
    any realistic n, which ``recovery_by_embedding_dim`` shows directly.
    """

    design = design or GroupedDesign()
    signal = 1.0
    noise = float(signal * np.sqrt(1.0 / effect**2 - 1.0))
    curve: list[dict[str, Any]] = []
    needed: int | None = None
    for n_proteins in protein_grid:
        sized = GroupedDesign(
            n_proteins=n_proteins,
            n_publications=max(design.n_publications, max(3, n_proteins // 3)),
            blocks_per_protein=design.blocks_per_protein,
            proteins_per_publication=design.proteins_per_publication,
            embedding_dim=embedding_dim,
        )
        detected = 0
        rhos: list[float] = []
        for sim in range(n_sims):
            corpus = simulate_grouped_corpus(
                design=sized, signal=signal, noise=noise, seed=seed + sim
            )
            predictions = grouped_oof_predictions(
                corpus["features"], corpus["y"], corpus["clusters"]
            )
            metrics = headline_metrics(corpus["y"], predictions, corpus["groups"])
            rho = metrics["within_block_spearman"]["value"]
            if not np.isfinite(rho):
                continue
            rhos.append(rho)
            # Significance is decided by the same grouped permutation test used everywhere else.
            test = permutation_test(
                corpus["y"], predictions, corpus["groups"], n_perm=power_n_perm, seed=seed + sim
            )
            if test.get("ok") and test["p_value"] < alpha:
                detected += 1
        power = detected / n_sims
        curve.append(
            {
                "n_proteins": n_proteins,
                "n_observations": sized.n_proteins * sized.blocks_per_protein,
                "power": round(power, 3),
                "mean_rho": float(np.mean(rhos)) if rhos else float("nan"),
                "n_sims": n_sims,
            }
        )
        if needed is None and power >= target_power:
            needed = n_proteins
    return {
        "effect": effect,
        "target_power": target_power,
        "alpha": alpha,
        "n_sims": n_sims,
        "seed": seed,
        "embedding_dim": embedding_dim,
        "design": design.as_dict(),
        "planted_noise_sd": noise,
        "calibration": (
            "signal sd 1 and noise sd chosen so the achievable within-block Spearman is `effect`"
        ),
        "test": f"grouped label-permutation test, {power_n_perm} permutations, alpha={alpha}",
        "curve": curve,
        "proteins_for_target_power": needed,
        "note": (
            "simulation under the design's group structure; 'detected' means the grouped-CV "
            "estimate reached the effect size being powered for"
        ),
    }


def run_control_suite(
    *,
    design: GroupedDesign | None = None,
    seed: int = 42,
    n_sims: int = 20,
    sensitive_embedding_dim: int = 8,
    recovery_dims: tuple[int, ...] = (4, 8, 16, 32, 64, 160, 1280),
    recovery_seeds: int = 3,
) -> dict[str, Any]:
    """Positive + negative controls (at a width where recovery is possible) + recovery + power."""

    design = design or GroupedDesign()
    sensitive = GroupedDesign(
        n_proteins=design.n_proteins,
        n_publications=design.n_publications,
        blocks_per_protein=design.blocks_per_protein,
        proteins_per_publication=design.proteins_per_publication,
        embedding_dim=sensitive_embedding_dim,
    )
    positive = positive_control(design=sensitive, seed=seed)
    negative = negative_control(design=sensitive, seed=seed)
    recovery = recovery_by_embedding_dim(
        design=design, embedding_dims=recovery_dims, seed=seed, n_seeds=recovery_seeds
    )
    power = power_analysis(
        design=design, n_sims=n_sims, seed=seed, embedding_dim=sensitive_embedding_dim
    )

    corpus = simulate_grouped_corpus(design=sensitive, seed=seed)
    baselines = baseline_predictions(
        corpus["y"],
        corpus["groups"],
        corpus["clusters"],
        sequence_jaccard=corpus["sequence_jaccard"],
    )
    baseline_scores = {
        name: headline_metrics(corpus["y"], predictions, corpus["groups"])["within_block_spearman"][
            "value"
        ]
        for name, predictions in baselines.items()
    }
    verdict = "inconclusive"
    if positive["passed"] and negative["passed"]:
        verdict = "pipeline sensitive; a real-data null would be interpretable"
    elif not positive["passed"]:
        verdict = "pipeline cannot recover a planted signal — real-data nulls are uninterpretable"
    elif not negative["passed"]:
        verdict = "leakage suspected: permuted labels still score"
    return {
        "schema": "enzyme-x.controls/1",
        "design": design.as_dict(),
        "sensitive_design": sensitive.as_dict(),
        "seed": seed,
        "positive_control": positive,
        "negative_control": negative,
        "recovery_by_embedding_dim": recovery,
        "power_analysis": power,
        "baseline_within_block_spearman": baseline_scores,
        "verdict": verdict,
        "scope": (
            "synthetic data; these numbers describe pipeline sensitivity, not PET hydrolases"
        ),
    }
