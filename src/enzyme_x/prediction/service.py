"""Phase 3 prediction service (orchestration layer).

Coordinates targets → datasets → CV training → run registry → champion
models → domain-aware prediction. The locked test set (when requested) is
held out of *all* fitting and selection; it is only ever scored after
training, and champion selection uses out-of-fold CV metrics exclusively.
Random-split runs are retained as diagnostics but are ineligible for
champion promotion.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.core.exceptions import EnzymeXError, NotFoundError
from enzyme_x.core.security import confined_path, verify_sha256
from enzyme_x.database.models import Protein
from enzyme_x.database.prediction_models import (
    PredictionLog,
    RegisteredModel,
    TrainingRun,
)
from enzyme_x.database.repositories import PredictionRepository
from enzyme_x.prediction.data.audit import audit_experiments
from enzyme_x.prediction.data.builder import DatasetBuilder, dataset_summary, load_dataset_rows
from enzyme_x.prediction.data.conditions import canonicalize_conditions
from enzyme_x.prediction.data.units import convert as unit_convert
from enzyme_x.prediction.domain.applicability import assess_domain, build_domain_reference
from enzyme_x.prediction.evaluation.metrics import regression_metrics
from enzyme_x.prediction.evaluation.plots import render_run_plots
from enzyme_x.prediction.features.groups import (
    get_feature_configuration,
    list_feature_configurations,
)
from enzyme_x.prediction.features.matrix import assemble_matrix, split_columns
from enzyme_x.prediction.models.catalog import (
    MODEL_CATALOG,
    TREE_FAMILIES,
    is_available,
    list_model_specs,
)
from enzyme_x.prediction.models.pipelines import (
    build_pipeline,
    predict_original_scale,
    safe_pca_components,
)
from enzyme_x.prediction.models.training import run_cross_validation
from enzyme_x.prediction.splits.strategies import make_cv_splits, make_holdout_split, row_groups
from enzyme_x.prediction.targets.registry import (
    get_target,
    list_targets,
    resolve_target_transform,
)
from enzyme_x.prediction.uncertainty.conformal import (
    apply_interval,
    conformal_half_width,
    ensemble_std,
    per_group_coverage,
)

LOWER_BETTER = {"rmse", "mae", "median_absolute_error"}
EMBEDDING_COVERAGE_GATE = 0.9
SERVICE_VERSION = "prediction-service-1.0.0"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    for module in ("sklearn", "pandas", "scipy", "catboost", "xgboost"):
        try:
            mod = __import__(module)
            versions[module] = str(getattr(mod, "__version__", "unknown"))
        except Exception:  # noqa: BLE001
            versions.pop(module, None)
    return versions


def _jsonable_params(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            out[key] = value
        else:
            out[key] = str(value)
    return out


def run_summary(run: TrainingRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "run_key": run.run_key,
        "target_key": run.target_key,
        "dataset_id": run.dataset_id,
        "model_key": run.model_key,
        "feature_config_id": run.feature_config_id,
        "split_strategy": run.split_strategy,
        "target_transform": run.target_transform,
        "status": run.status,
        "seed": run.seed,
        "oof_metrics": run.metrics.get("oof") if run.metrics else None,
        "fold_summary": run.cv_summary,
        "locked_test_metrics": (
            run.locked_test_summary.get("metrics") if run.locked_test_summary else None
        ),
        "conformal": run.uncertainty_summary.get("conformal") if run.uncertainty_summary else None,
        "artifact_path": run.artifact_path,
        "artifact_checksum": run.artifact_checksum,
        "is_synthetic": run.is_synthetic,
        "error": run.error,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }


def model_summary(model: RegisteredModel) -> dict[str, Any]:
    manifest = model.manifest or {}
    return {
        "id": model.id,
        "model_key": model.model_key,
        "run_id": model.run_id,
        "target_key": model.target_key,
        "version": model.version,
        "status": model.status,
        "source_model_key": manifest.get("source_model_key"),
        "feature_config_id": manifest.get("feature_config_id"),
        "split_strategy": manifest.get("split_strategy"),
        "target_transform": manifest.get("target_transform"),
        "unit": manifest.get("unit"),
        "conformal_half_width": (manifest.get("conformal") or {}).get("half_width"),
        "promoted_at": model.promoted_at.isoformat() if model.promoted_at else None,
        "created_at": model.created_at.isoformat() if model.created_at else None,
    }


class PredictionService:
    def __init__(self, session: Session, settings: Settings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.repo = PredictionRepository(session)

    # -- targets / audit ---------------------------------------------------------
    def register_targets(self) -> list[dict[str, Any]]:
        for target in list_targets():
            self.repo.upsert_target(
                target_key=target.id,
                name=target.name,
                description=target.description,
                dimension=target.dimension,
                canonical_unit=target.canonical_unit,
                definition=target.model_dump(mode="json"),
                enabled=target.enabled,
            )
        self.session.commit()
        return [
            {
                "target_key": t.target_key,
                "name": t.name,
                "dimension": t.dimension,
                "canonical_unit": t.canonical_unit,
                "enabled": t.enabled,
            }
            for t in self.repo.list_targets()
        ]

    def audit(self) -> dict[str, Any]:
        return audit_experiments(self.session)

    def import_pazy(self) -> dict[str, Any]:
        from enzyme_x.prediction.data.pazy_download import import_pazy_archive

        result = import_pazy_archive(self.session, self.settings)
        # Importing experiments does not change target definitions.
        self.register_targets()
        return result

    # -- datasets ------------------------------------------------------------------
    def build_dataset(
        self,
        target_key: str,
        *,
        aggregation: str = "median",
        embedding_model_name: str | None = None,
        cluster_threshold: float | None = None,
    ) -> dict[str, Any]:
        builder = DatasetBuilder(self.session, self.settings)
        return builder.build(
            target_key,
            aggregation=aggregation,
            embedding_model_name=embedding_model_name,
            cluster_threshold=cluster_threshold,
        )

    def list_datasets(self, target_key: str | None = None) -> list[dict[str, Any]]:
        return [dataset_summary(d, self.session) for d in self.repo.list_datasets(target_key)]

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        dataset = self.repo.get_dataset(dataset_id)
        if dataset is None:
            raise NotFoundError("PredictionDataset", dataset_id)
        return dataset_summary(dataset, self.session)

    def _resolve_dataset(
        self, target_key: str, dataset_id: str | None, dataset_version: int | None
    ) -> Any:
        if dataset_id:
            dataset = self.repo.get_dataset(dataset_id)
            if dataset is None:
                raise NotFoundError("PredictionDataset", dataset_id)
            return dataset
        if dataset_version is not None:
            dataset = self.repo.dataset_by_version(target_key, dataset_version)
            if dataset is None:
                raise NotFoundError("PredictionDataset", f"{target_key}:v{dataset_version}")
            return dataset
        datasets = self.repo.list_datasets(target_key, limit=1)
        if not datasets:
            raise NotFoundError("PredictionDataset", f"{target_key}:none-built")
        return datasets[0]

    # -- training ---------------------------------------------------------------------
    def train_runs(
        self,
        *,
        target_key: str,
        dataset_id: str | None = None,
        dataset_version: int | None = None,
        model_keys: Sequence[str] | None = None,
        feature_config_ids: Sequence[str] | None = None,
        split_strategy: str = "sequence_cluster",
        target_transform: str = "auto",
        seed: int | None = None,
        n_splits: int = 5,
        locked_test_fraction: float = 0.0,
        evaluate_locked_test: bool = False,
        alpha: float = 0.1,
    ) -> dict[str, Any]:
        seed = int(seed if seed is not None else self.settings.prediction_random_seed)
        target = get_target(target_key)
        if target is None:
            raise EnzymeXError(f"unknown prediction target {target_key!r}")
        requested_target_transform = target_transform
        target_transform = resolve_target_transform(target, target_transform)
        if target_transform not in ("identity", "log1p"):
            raise EnzymeXError("target_transform must be 'auto', 'identity', or 'log1p'")
        if target_transform not in target.permitted_transformations:
            raise EnzymeXError(
                f"target {target_key!r} does not permit {target_transform} transformation"
            )
        self.register_targets()
        dataset = self._resolve_dataset(target_key, dataset_id, dataset_version)
        rows = load_dataset_rows(self.session, self.settings, dataset)
        y_all = np.array([float(r["y"]) for r in rows], dtype=float)
        warnings: list[str] = []
        if split_strategy == "random":
            warnings.append(
                "random split is diagnostic only: identical/related proteins may "
                "appear in train and test; do not report as generalization evidence"
            )
        base_summary: dict[str, Any] = {
            "target_key": target_key,
            "dataset": dataset_summary(dataset, self.session),
            "split_strategy": split_strategy,
            "target_transform": target_transform,
            "requested_target_transform": requested_target_transform,
            "resolved_target_transform": target_transform,
            "seed": seed,
            "warnings": warnings,
            "skipped_configs": [],
            "skipped_models": [],
            "runs": [],
        }
        if dataset.status != "ready" or not rows:
            base_summary["status"] = "not_eligible"
            base_summary["reasons"] = (dataset.eligibility or {}).get("reasons") or [
                "dataset_not_ready"
            ]
            return base_summary

        # Locked test selection (never used for fitting/selection).
        work_idx = np.arange(len(rows))
        locked_idx = np.array([], dtype=int)
        locked_meta: dict[str, Any] = {
            "fraction_requested": locked_test_fraction,
            "n_locked": 0,
            "evaluated": bool(evaluate_locked_test and locked_test_fraction > 0),
            "used_for_selection": False,
        }
        cluster_assignments = (dataset.manifest or {}).get("cluster_assignments_protein_id", {})
        if locked_test_fraction and locked_test_fraction > 0:
            groups_all = row_groups(
                rows, strategy=split_strategy, cluster_assignments=cluster_assignments
            )
            holdout, meta = make_holdout_split(
                len(rows),
                groups_all,
                strategy=split_strategy,
                test_fraction=locked_test_fraction,
                seed=seed,
            )
            if holdout is None:
                warnings.append(
                    f"locked test split not estimable ({meta.get('reason')}); proceeded without it"
                )
            else:
                work_idx, locked_idx = holdout
                locked_meta.update({"n_locked": int(len(locked_idx)), **meta})

        rows_work = [rows[i] for i in work_idx]
        y_work = y_all[work_idx]
        if target_transform == "log1p" and float(np.min(y_work)) <= -1.0:
            base_summary["status"] = "not_eligible"
            base_summary["reasons"] = ["log1p_requires_target_values_above_-1"]
            return base_summary

        config_ids = list(feature_config_ids or [c.id for c in list_feature_configurations()])
        requested_models = list(model_keys or [s.key for s in list_model_specs()])
        available_models = []
        for key in requested_models:
            if key not in MODEL_CATALOG:
                base_summary["skipped_models"].append({"model_key": key, "reason": "unknown_model"})
            elif not is_available(key):
                base_summary["skipped_models"].append(
                    {"model_key": key, "reason": "optional_dependency_not_installed"}
                )
            else:
                available_models.append(key)

        groups_work = row_groups(
            rows_work, strategy=split_strategy, cluster_assignments=cluster_assignments
        )
        splits, split_meta = make_cv_splits(
            len(rows_work), groups_work, strategy=split_strategy, n_splits=n_splits, seed=seed
        )
        if not split_meta.get("estimable"):
            base_summary["status"] = "not_eligible"
            base_summary["reasons"] = [split_meta.get("reason", "cv_not_estimable")]
            return base_summary
        if split_meta.get("adjusted"):
            warnings.append(
                f"CV folds reduced to {split_meta['n_splits']} (only "
                f"{split_meta['unique_groups']} independent groups)"
            )

        cluster_groups = [str(r.get("cluster_key") or r.get("protein_id")) for r in rows_work]
        publication_groups = [
            str(r.get("publication_id") or "unknown_publication") for r in rows_work
        ]

        for config_id in config_ids:
            config = get_feature_configuration(config_id)
            if config is None:
                base_summary["skipped_configs"].append(
                    {"config_id": config_id, "reason": "unknown_feature_configuration"}
                )
                continue
            X, block_columns = assemble_matrix(
                rows_work,
                blocks=config.blocks,
                embedding_dim=dataset.embedding_dim,
            )
            if "embedding" in config.blocks:
                coverage = (
                    float(np.mean([bool(r.get("has_embedding")) for r in rows_work]))
                    if rows_work
                    else 0.0
                )
                if coverage < EMBEDDING_COVERAGE_GATE:
                    base_summary["skipped_configs"].append(
                        {
                            "config_id": config_id,
                            "reason": f"embedding_coverage_{coverage:.2f}_below_gate",
                        }
                    )
                    continue
            columns = split_columns(block_columns)
            numeric_cols = [c for c in columns["numeric"] if X[c].notna().any()]
            categorical_cols = columns["categorical"]
            embedding_cols = block_columns.get("embedding", [])
            domain_reference = build_domain_reference(X, embedding_cols=embedding_cols, y=y_work)

            for model_key in available_models:
                summary = self._train_single(
                    target=target,
                    dataset=dataset,
                    config=config,
                    model_key=model_key,
                    X=X,
                    y=y_work,
                    y_all=y_all,
                    rows=rows,
                    work_idx=work_idx,
                    locked_idx=locked_idx,
                    locked_meta=locked_meta,
                    evaluate_locked=evaluate_locked_test,
                    splits=splits,
                    split_meta=split_meta,
                    numeric_cols=numeric_cols,
                    categorical_cols=categorical_cols,
                    embedding_cols=embedding_cols,
                    split_strategy=split_strategy,
                    target_transform=target_transform,
                    requested_target_transform=requested_target_transform,
                    seed=seed,
                    alpha=alpha,
                    cluster_groups=cluster_groups,
                    publication_groups=publication_groups,
                    domain_reference=domain_reference,
                )
                base_summary["runs"].append(summary)

        base_summary["status"] = "completed" if base_summary["runs"] else "not_eligible"
        if not base_summary["runs"]:
            base_summary.setdefault("reasons", ["no_model_runs_executed"])
        return base_summary

    def _train_single(self, **kw: Any) -> dict[str, Any]:
        model_key = kw["model_key"]
        config = kw["config"]
        dataset = kw["dataset"]
        target = kw["target"]
        seed = int(kw["seed"])
        spec = MODEL_CATALOG[model_key]

        repeat_index = len(
            [
                r
                for r in self.repo.list_runs(target.id, limit=1000)
                if r.dataset_id == dataset.id
                and r.model_key == model_key
                and r.feature_config_id == config.id
                and r.split_strategy == kw["split_strategy"]
                and r.target_transform == kw["target_transform"]
                and r.seed == seed
            ]
        )
        run_key = hashlib.sha256(
            json.dumps(
                {
                    "dataset_id": dataset.id,
                    "dataset_checksum": dataset.artifact_checksum,
                    "target": target.id,
                    "model": model_key,
                    "config": config.id,
                    "strategy": kw["split_strategy"],
                    "transform": kw["target_transform"],
                    "seed": seed,
                    "repeat": repeat_index,
                    "library_versions": library_versions(),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        def make_pipeline(n_train: int) -> Any:
            pca = None
            if kw["embedding_cols"] and spec.family not in TREE_FAMILIES:
                pca = safe_pca_components(len(kw["embedding_cols"]), n_train)
            return build_pipeline(
                model_key,
                numeric_cols=kw["numeric_cols"],
                categorical_cols=kw["categorical_cols"],
                embedding_cols=kw["embedding_cols"],
                seed=seed,
                target_transform=kw["target_transform"],
                pca_components=pca,
            )

        run = TrainingRun(
            run_key=run_key,
            target_key=target.id,
            dataset_id=dataset.id,
            model_key=model_key,
            feature_config_id=config.id,
            split_strategy=kw["split_strategy"],
            target_transform=kw["target_transform"],
            status="failed",
            seed=seed,
            is_synthetic=bool(dataset.is_synthetic),
            split_summary={
                **kw["split_meta"],
                "locked_test": kw["locked_meta"],
            },
        )
        self.session.add(run)
        self.session.flush()
        try:
            cv = run_cross_validation(
                make_pipeline,
                kw["X"],
                kw["y"],
                kw["splits"],
                cluster_groups=kw["cluster_groups"],
                publication_groups=kw["publication_groups"],
                target_transform=kw["target_transform"],
            )
            oof = cv["oof_predictions"]
            conformal = conformal_half_width(kw["y"], oof, alpha=float(kw["alpha"]))
            observed = np.isfinite(oof)
            coverage_by_cluster = per_group_coverage(
                kw["y"][observed],
                oof[observed],
                np.asarray(kw["cluster_groups"])[observed],
                conformal.get("half_width"),
            )

            final_pipeline = make_pipeline(int(len(kw["y"])))
            final_pipeline.fit(kw["X"], kw["y"])

            locked_summary: dict[str, Any] = {"metrics": None}
            if kw["evaluate_locked"] and len(kw["locked_idx"]) > 0:
                # kw["X"] rows align with work_idx order; final model was fit on
                # work rows only, so score locked rows assembled separately.
                locked_rows = [kw["rows"][int(i)] for i in kw["locked_idx"]]
                X_locked, _ = assemble_matrix(
                    locked_rows,
                    blocks=config.blocks,
                    embedding_dim=dataset.embedding_dim,
                )
                # Align columns to training X (assemble order is deterministic
                # per config, but be explicit for safety).
                X_locked = X_locked.reindex(columns=kw["X"].columns)
                locked_pred = predict_original_scale(
                    final_pipeline,
                    X_locked,
                    target_transform=kw["target_transform"],
                )
                locked_summary = {
                    "metrics": regression_metrics(kw["y_all"][kw["locked_idx"]], locked_pred),
                    "n": int(len(kw["locked_idx"])),
                    "evaluated": True,
                    "used_for_selection": False,
                }

            # Artifacts.
            run_dir = self.settings.prediction_runs_dir / target.id / run_key[:16]
            run_dir.mkdir(parents=True, exist_ok=True)
            model_path = run_dir / "model.pkl"
            with model_path.open("wb") as handle:
                pickle.dump(final_pipeline, handle, protocol=4)
            oof_payload = {
                "y_true": kw["y"].tolist(),
                "oof_predictions": [None if not np.isfinite(v) else float(v) for v in oof],
                "cluster_groups": kw["cluster_groups"],
                "publication_groups": kw["publication_groups"],
                "row_indices_work_order": [int(i) for i in kw["work_idx"]],
            }
            oof_path = run_dir / "oof_predictions.json.gz"
            with gzip.open(oof_path, "wt", encoding="utf-8") as handle:
                json.dump(oof_payload, handle)
            plots = render_run_plots(
                kw["y"][observed], oof[observed], run_dir, title_prefix=model_key
            )
            estimator = final_pipeline
            if hasattr(estimator, "regressor_"):
                estimator = estimator.regressor_
            hyperparams = _jsonable_params(estimator.named_steps["model"].get_params())
            manifest = {
                "service_version": SERVICE_VERSION,
                "run_key": run_key,
                "target_key": target.id,
                "unit": target.canonical_unit,
                "source_model_key": model_key,
                "model_name": spec.name,
                "feature_config_id": config.id,
                "blocks": config.blocks,
                "numeric_cols": kw["numeric_cols"],
                "categorical_cols": kw["categorical_cols"],
                "embedding_cols": kw["embedding_cols"],
                "descriptor_names": [
                    c[len("desc_") :] for c in kw["numeric_cols"] if c.startswith("desc_")
                ],
                "embedding_model_name": dataset.embedding_model_name,
                "embedding_dim": dataset.embedding_dim,
                "split_strategy": kw["split_strategy"],
                "target_transform": kw["target_transform"],
                "requested_target_transform": kw.get("requested_target_transform"),
                "resolved_target_transform": kw["target_transform"],
                "prediction_scale": "original_target_units",
                "seed": seed,
                "conformal": conformal,
                "oof_metrics": cv["oof_metrics"],
                "domain_reference": kw["domain_reference"],
                "library_versions": library_versions(),
                "dataset_id": dataset.id,
                "dataset_version": dataset.version,
                "dataset_checksum": dataset.artifact_checksum,
                "is_synthetic": bool(dataset.is_synthetic),
                "plots": plots,
                "hyperparameters": hyperparams,
            }
            manifest_path = run_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )

            run.status = "completed"
            run.hyperparameters = hyperparams
            run.metrics = {
                "oof": cv["oof_metrics"],
                "per_cluster": cv["per_cluster_metrics"],
                "per_publication": cv["per_publication_metrics"],
                "residuals": cv["residuals"],
                "plots": plots,
            }
            run.cv_summary = cv["fold_summary"]
            run.split_summary = {
                **kw["split_meta"],
                "fold_metrics": cv["fold_metrics"],
                "locked_test": kw["locked_meta"],
            }
            run.locked_test_summary = locked_summary
            run.uncertainty_summary = {
                "conformal": conformal,
                "coverage_by_cluster": coverage_by_cluster,
            }
            run.artifact_path = str(model_path.relative_to(self.settings.data_dir))
            run.artifact_checksum = _sha256_file(model_path)
            run.error = None
        except Exception as exc:  # noqa: BLE001 - retained as a failed run record
            run.status = "failed"
            run.error = f"{type(exc).__name__}: {exc}"
            self.session.commit()
            summary = run_summary(run)
            summary["error"] = run.error
            return summary
        self.session.commit()
        self.session.refresh(run)
        return run_summary(run)

    # -- runs / models ------------------------------------------------------------------
    def list_runs(self, target_key: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return [run_summary(r) for r in self.repo.list_runs(target_key, limit=limit)]

    def get_run(self, run_id: str) -> dict[str, Any]:
        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError("TrainingRun", run_id)
        summary = run_summary(run)
        summary["metrics_detail"] = run.metrics
        summary["split_summary"] = run.split_summary
        summary["uncertainty_summary"] = run.uncertainty_summary
        summary["hyperparameters"] = run.hyperparameters
        return summary

    # -- Sprint 5: experiments, leakage, optimisation, uncertainty audit ----

    def experiment_manifest(self, run_id: str) -> dict[str, Any]:
        """Unified, sealed experiment manifest for one training run."""
        from enzyme_x.prediction.evaluation.experiments import (
            build_run_experiment_manifest,
        )
        from enzyme_x.prediction.targets.registry import get_target

        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError("TrainingRun", run_id)
        dataset = self.repo.get_dataset(run.dataset_id)
        target = get_target(run.target_key)
        summary = self.get_run(run_id)
        return build_run_experiment_manifest(
            run_summary={
                "id": run.id,
                "run_key": run.run_key,
                "model_key": run.model_key,
                "feature_config_id": run.feature_config_id,
                "split_strategy": run.split_strategy,
                "target_transform": run.target_transform,
                "seed": run.seed,
                "hyperparameters": run.hyperparameters,
                "status": run.status,
                "error": run.error,
                "artifact_path": run.artifact_path,
                "artifact_checksum": run.artifact_checksum,
                "is_synthetic": run.is_synthetic,
                "oof_metrics": summary.get("oof_metrics"),
                "cv_summary": run.cv_summary,
                "uncertainty_summary": run.uncertainty_summary,
                "warnings": run.metrics.get("warnings") if run.metrics else [],
            },
            dataset_manifest=(dataset.manifest if dataset else {}) or {},
            dataset_id=run.dataset_id,
            dataset_version=dataset.version if dataset else None,
            dataset_checksum=(
                (dataset.manifest or {}).get("dataset_checksum") if dataset else None
            ),
            target_key=run.target_key,
            target_unit=target.canonical_unit if target else None,
        )

    def compare_runs(self, run_a: str, run_b: str) -> dict[str, Any]:
        """Equivalence-checked comparison of two runs (champion-safe)."""
        from enzyme_x.prediction.evaluation.experiments import (
            compare_manifests,
            summarise_run_identity,
        )

        manifest_a = self.experiment_manifest(run_a)
        manifest_b = self.experiment_manifest(run_b)
        comparison = compare_manifests(manifest_a, manifest_b)
        return {
            **comparison,
            "run_a": summarise_run_identity(self.get_run(run_a)),
            "run_b": summarise_run_identity(self.get_run(run_b)),
        }

    def replay_run(self, run_id: str) -> dict[str, Any]:
        """Re-execute a recorded run's exact configuration on its dataset.

        Refuses (rather than silently retraining) when the dataset's
        manifest checksum has changed since the recorded run — replay
        onto different data would forge reproducibility evidence.
        """
        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError("TrainingRun", run_id)
        dataset = self.repo.get_dataset(run.dataset_id)
        if dataset is None:
            raise NotFoundError("PredictionDataset", run.dataset_id)
        recorded_manifest = self.experiment_manifest(run_id)
        recorded_checksum = (recorded_manifest.get("dataset") or {}).get("dataset_checksum")
        current_checksum = (dataset.manifest or {}).get("dataset_checksum")
        if recorded_checksum and current_checksum and recorded_checksum != current_checksum:
            raise EnzymeXError(
                "dataset checksum changed since the recorded run "
                f"({current_checksum} != {recorded_checksum}); refusing to replay "
                "onto different data"
            )
        # A replay must reproduce the recorded design, fold count included: fixing
        # this at 5 silently compared a 5-fold run against a recorded 3-fold one.
        recorded_n_splits = int((run.split_summary or {}).get("n_splits") or 5)
        result = self.train_runs(
            target_key=run.target_key,
            dataset_id=run.dataset_id,
            model_keys=[run.model_key],
            feature_config_ids=[run.feature_config_id],
            split_strategy=run.split_strategy,
            target_transform=run.target_transform,
            seed=run.seed,
            n_splits=recorded_n_splits,
        )
        return {
            "replayed_run_id": run.id,
            "recorded_dataset_checksum": recorded_checksum,
            "result": result,
        }

    def _modelling_frame(self, target_key: str, dataset_id: str | None = None) -> dict[str, Any]:
        """Build + assemble the modelling frame (shared by Sprint 5 tools)."""
        target = get_target(target_key)
        if target is None:
            raise EnzymeXError(f"unknown prediction target {target_key!r}")
        self.register_targets()
        if dataset_id is None:
            built = self.build_dataset(target_key)
            dataset_id = built.get("id") if built.get("status") == "ready" else None
            if dataset_id is None:
                return {
                    "status": "not_eligible",
                    "target_key": target_key,
                    "reasons": (built.get("eligibility") or {}).get("reasons")
                    or [built.get("status") or "dataset_not_ready"],
                    "dataset_id": built.get("id"),
                    "dataset_status": built.get("status"),
                }
        dataset = self._resolve_dataset(target_key, dataset_id, None)
        if dataset.status != "ready":
            return {
                "status": "not_eligible",
                "target_key": target_key,
                "reasons": (dataset.eligibility or {}).get("reasons") or ["dataset_not_ready"],
                "dataset_id": dataset.id,
                "dataset_status": dataset.status,
            }
        rows = load_dataset_rows(self.session, self.settings, dataset)
        # Blocks actually present in this dataset (absent blocks are reported
        # by callers, never zero-filled): embedding/structure are opt-in.
        blocks: list[str] = ["conditions", "descriptors"]
        if any(r.get("embedding") is not None for r in rows):
            blocks.append("embedding")
        if any(r.get("structure") is not None for r in rows):
            blocks.append("structure")
        X, block_columns = assemble_matrix(rows, blocks=blocks)
        columns = split_columns(block_columns)
        cluster_assignments = (dataset.manifest or {}).get("cluster_assignments_protein_id", {})
        return {
            "status": "ready",
            "target_key": target_key,
            "dataset": dataset,
            "rows": rows,
            "y": np.array([float(r["y"]) for r in rows], dtype=float),
            "X": X,
            "block_columns": block_columns,
            "numeric_cols": columns["numeric"],
            "categorical_cols": columns["categorical"],
            "embedding_cols": block_columns.get("embedding", []),
            "cluster_assignments": cluster_assignments,
            "is_synthetic": bool(dataset.is_synthetic),
        }

    def leakage_audit(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        strategy: str = "sequence_cluster",
    ) -> dict[str, Any]:
        """Automated leakage audit on the built dataset under a split strategy."""
        from enzyme_x.prediction.evaluation.leakage import audit_leakage
        from enzyme_x.prediction.splits.strategies import (
            make_cv_splits,
            row_groups,
        )

        frame = self._modelling_frame(target_key, dataset_id)
        if frame["status"] != "ready":
            return {**frame, "audit": None}
        rows = frame["rows"]
        groups = row_groups(
            rows, strategy=strategy, cluster_assignments=frame["cluster_assignments"]
        )
        splits, meta = make_cv_splits(len(rows), groups, strategy=strategy, n_splits=5)
        report = audit_leakage(
            rows,
            splits if splits else None,
            strategy=strategy,
            feature_columns=list(frame["X"].columns),
        )
        return {
            "status": "ready",
            "target_key": target_key,
            "strategy": strategy,
            "split_metadata": meta,
            "n_rows": len(rows),
            "is_synthetic": frame["is_synthetic"],
            **report,
        }

    def optimize(
        self,
        target_key: str,
        model_key: str,
        *,
        n_trials: int = 12,
        seed: int | None = None,
        dataset_id: str | None = None,
        strategy: str = "sequence_cluster",
        locked_test_fraction: float = 0.2,
        storage: str | None = None,
    ) -> dict[str, Any]:
        """Optuna study on TRAINING rows only (locked test excluded first)."""
        from enzyme_x.prediction.models.optuna_search import run_optuna_study
        from enzyme_x.prediction.splits.strategies import (
            make_holdout_split,
            row_groups,
        )

        seed = int(seed if seed is not None else self.settings.prediction_random_seed)
        frame = self._modelling_frame(target_key, dataset_id)
        if frame["status"] != "ready":
            return {**frame, "study": None}
        rows, X, y = frame["rows"], frame["X"], frame["y"]
        groups_all = row_groups(
            rows, strategy=strategy, cluster_assignments=frame["cluster_assignments"]
        )
        work_idx = np.arange(len(rows))
        locked_meta: dict[str, Any] = {"n_locked": 0}
        if locked_test_fraction and locked_test_fraction > 0:
            holdout, meta = make_holdout_split(
                len(rows),
                groups_all,
                strategy=strategy,
                test_fraction=locked_test_fraction,
                seed=seed,
            )
            if holdout is not None:
                work_idx, locked_idx = holdout
                locked_meta = {
                    "n_locked": int(len(locked_idx)),
                    "used_for_selection": False,
                    **meta,
                }
            else:
                locked_meta = {"n_locked": 0, "not_estimable": meta.get("reason")}
        study = run_optuna_study(
            model_key,
            X.iloc[work_idx],
            y[work_idx],
            groups_all[work_idx],
            numeric_cols=frame["numeric_cols"],
            categorical_cols=frame["categorical_cols"],
            embedding_cols=frame["embedding_cols"],
            n_trials=n_trials,
            seed=seed,
            storage=storage,
            strategy=strategy,
        )
        return {
            "status": "ready",
            "target_key": target_key,
            "model_key": model_key,
            "locked_test": locked_meta,
            "is_synthetic": frame["is_synthetic"],
            "study": study,
        }

    def benchmark_models(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        strategy: str = "sequence_cluster",
        n_splits: int = 3,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Same-protocol comparison across available single-target models."""
        from enzyme_x.prediction.models.catalog import MODEL_CATALOG, is_available
        from enzyme_x.prediction.models.pipelines import build_pipeline, safe_pca_components
        from enzyme_x.prediction.models.training import run_cross_validation
        from enzyme_x.prediction.splits.strategies import make_cv_splits, row_groups

        seed = int(seed if seed is not None else self.settings.prediction_random_seed)
        frame = self._modelling_frame(target_key, dataset_id)
        if frame["status"] != "ready":
            return {**frame, "benchmarks": []}
        rows, X, y = frame["rows"], frame["X"], frame["y"]
        groups = row_groups(
            rows, strategy=strategy, cluster_assignments=frame["cluster_assignments"]
        )
        splits, meta = make_cv_splits(
            len(rows), groups, strategy=strategy, n_splits=n_splits, seed=seed
        )
        if not splits:
            return {
                "status": "not_estimable",
                "target_key": target_key,
                "reason": meta.get("reason"),
                "benchmarks": [],
            }
        results: list[dict[str, Any]] = []
        for model_key, spec in sorted(MODEL_CATALOG.items()):
            if spec.family in {"multi_task"}:
                results.append(
                    {
                        "model_key": model_key,
                        "status": "skipped",
                        "reason": (
                            "multi-target container; benchmark per-endpoint via MultiTaskHeads"
                        ),
                    }
                )
                continue
            if not is_available(model_key):
                results.append(
                    {
                        "model_key": model_key,
                        "status": "skipped",
                        "reason": "optional_dependency_missing",
                    }
                )
                continue

            def make_pipeline(n_train: int, _key: str = model_key, _spec: Any = spec) -> Any:
                pca = None
                if frame["embedding_cols"] and _spec.family not in TREE_FAMILIES:
                    pca = safe_pca_components(len(frame["embedding_cols"]), n_train)
                return build_pipeline(
                    _key,
                    numeric_cols=frame["numeric_cols"],
                    categorical_cols=frame["categorical_cols"],
                    embedding_cols=frame["embedding_cols"],
                    seed=seed,
                    pca_components=pca,
                )

            try:
                cv = run_cross_validation(make_pipeline, X, y, splits)
                results.append(
                    {
                        "model_key": model_key,
                        "status": "evaluated",
                        "oof_metrics": cv["oof_metrics"],
                    }
                )
            except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                results.append(
                    {
                        "model_key": model_key,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        results.sort(
            key=lambda r: (
                r["status"] != "evaluated",
                (r.get("oof_metrics") or {}).get("mae", float("inf")),
            )
        )
        return {
            "status": "ready",
            "target_key": target_key,
            "strategy": strategy,
            "split_metadata": meta,
            "n_rows": len(rows),
            "is_synthetic": frame["is_synthetic"],
            "benchmarks": results,
        }

    def uncertainty_audit(self, run_id: str) -> dict[str, Any]:
        """Coverage audit from a run's stored OOF predictions (read-only)."""
        import gzip as _gzip

        from enzyme_x.prediction.uncertainty.conformal import (
            coverage_report,
            cross_conformal_half_widths,
        )

        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError("TrainingRun", run_id)
        audit: dict[str, Any] = {
            "run_id": run.id,
            "model_key": run.model_key,
            "stored_conformal": (run.uncertainty_summary or {}).get("conformal"),
        }
        if not run.artifact_path:
            return {**audit, "status": "unavailable", "reason": "run has no artifact/OOF payload"}
        oof_path = (self.settings.data_dir / run.artifact_path).parent / "oof_predictions.json.gz"
        if not oof_path.exists():
            return {**audit, "status": "unavailable", "reason": "OOF payload missing for run"}
        with _gzip.open(oof_path, "rt", encoding="utf-8") as handle:
            payload = json.loads(handle.read())
        y_true = np.array(payload["y_true"], dtype=float)
        oof = np.array(
            [np.nan if v is None else float(v) for v in payload["oof_predictions"]], dtype=float
        )
        fold_ids = np.arange(len(y_true)) % 5  # deterministic pseudo-folding fallback
        stored = audit["stored_conformal"] or {}
        half_width = stored.get("half_width")
        report = coverage_report(
            y_true,
            oof,
            half_width,
            groups={
                "cluster": payload.get("cluster_groups") or [],
                "publication": payload.get("publication_groups") or [],
            },
        )
        cross = cross_conformal_half_widths(y_true, oof, fold_ids, alpha=0.1)
        return {
            **audit,
            "status": "ready",
            "coverage_report": report,
            "cross_conformal": {k: v for k, v in cross.items() if k != "half_widths"},
            "method_audit": (
                "stored interval uses OOF-residual calibration; coverage on the same "
                "OOF predictions is descriptive, not an independent finite-sample "
                "guarantee (see uncertainty/conformal.py Sprint 5 audit)"
            ),
        }

    def list_models(
        self, target_key: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        return [model_summary(m) for m in self.repo.list_models(target_key, status=status)]

    def get_model(self, model_id: str) -> dict[str, Any]:
        model = self._resolve_model(model_id)
        summary = model_summary(model)
        summary["manifest"] = {
            k: v for k, v in (model.manifest or {}).items() if k != "domain_reference"
        }
        return summary

    def _resolve_model(self, identifier: str) -> RegisteredModel:
        model = self.repo.get_model(identifier) or self.repo.model_by_key(identifier)
        if model is None:
            raise NotFoundError("RegisteredModel", identifier)
        return model

    def _load_run_manifest(self, run: TrainingRun) -> dict[str, Any]:
        if not run.artifact_path:
            raise EnzymeXError(f"run {run.id} has no stored artifact")
        manifest_path = (self.settings.data_dir / run.artifact_path).parent / "manifest.json"
        if not manifest_path.exists():
            raise EnzymeXError(f"run manifest missing for run {run.id}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def register_model_from_run(self, run_id: str) -> dict[str, Any]:
        """Register a completed run as a candidate model (no promotion)."""
        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError("TrainingRun", run_id)
        if run.status != "completed":
            raise EnzymeXError(f"run {run_id!r} is not completed (status={run.status})")
        if run.split_strategy == "random":
            raise EnzymeXError("random-split runs are diagnostic only and cannot be registered")
        manifest = self._load_run_manifest(run)
        version = self.repo.latest_model_version(run.target_key) + 1
        model = RegisteredModel(
            model_key=f"{run.target_key}__{run.model_key}__v{version}",
            run_id=run.id,
            target_key=run.target_key,
            version=version,
            status="candidate",
            artifact_path=run.artifact_path,
            artifact_checksum=run.artifact_checksum,
            manifest={
                **manifest,
                "registered_from_run_id": run.id,
                "registered_from_run_key": run.run_key,
                "registered_at": datetime.now(UTC).isoformat(),
            },
        )
        self.session.add(model)
        self.session.commit()
        self.session.refresh(model)
        return model_summary(model)

    def promote_model(self, model_id: str) -> dict[str, Any]:
        """Promote a registered model to champion (previous champion archived)."""
        model = self._resolve_model(model_id)
        previous = self.repo.champion_for(model.target_key)
        if previous is not None and previous.id != model.id:
            previous.status = "archived"
            self.session.add(previous)
        model.status = "champion"
        model.promoted_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(model)
        return model_summary(model)

    def select_champion(self, target_key: str, *, metric: str = "rmse") -> dict[str, Any]:
        """Select the best leakage-safe completed run by CV metric and promote it.

        The locked test set is never consulted here.
        """
        if metric not in LOWER_BETTER and metric not in ("r2", "spearman"):
            raise EnzymeXError(f"unsupported selection metric {metric!r}")
        candidates = [
            r
            for r in self.repo.list_runs(target_key, limit=1000)
            if r.status == "completed"
            and r.split_strategy != "random"
            and isinstance((r.metrics or {}).get("oof"), dict)
            and (r.metrics.get("oof") or {}).get(metric) is not None
        ]
        if not candidates:
            raise EnzymeXError(
                f"no completed leakage-safe runs for target {target_key!r} "
                "with the requested metric; train models first"
            )

        def score(run: TrainingRun) -> float:
            value = float(run.metrics["oof"][metric])
            return value if metric in LOWER_BETTER else -value

        best = min(candidates, key=score)
        registered = self.register_model_from_run(best.id)
        promoted = self.promote_model(registered["id"])
        promoted["selection"] = {
            "metric": metric,
            "value": float(best.metrics["oof"][metric]),
            "candidates_considered": len(candidates),
            "locked_test_used": False,
        }
        return promoted

    def champion(self, target_key: str) -> dict[str, Any] | None:
        model = self.repo.champion_for(target_key)
        return model_summary(model) if model is not None else None

    # -- prediction ------------------------------------------------------------------------
    def _resolve_protein(self, identifier: str) -> Protein:
        protein = (
            self.session.get(Protein, identifier)
            or self.session.query(Protein).filter(Protein.uniprot_accession == identifier).first()
            or self.session.query(Protein).filter(Protein.source_id == identifier).first()
        )
        if protein is None:
            raise NotFoundError("Protein", identifier)
        return protein

    def predict(
        self,
        *,
        protein_id: str,
        model_id: str | None = None,
        model_key: str | None = None,
        target_key: str | None = None,
        conditions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if model_id or model_key:
            model = self._resolve_model(model_id or str(model_key))
        elif target_key:
            resolved = self.repo.champion_for(target_key)
            if resolved is None:
                raise NotFoundError("RegisteredModel", f"champion:{target_key}")
            model = resolved
        else:
            raise EnzymeXError("one of model_id, model_key, or target_key is required")
        manifest = model.manifest or {}
        if not model.artifact_path:
            raise EnzymeXError(f"model {model.model_key!r} has no artifact")
        # Phase 7 (C-1): confine the artifact to the managed data dir and
        # verify its SHA-256 against the registry BEFORE unpickling. A
        # missing/mismatched checksum rejects the load; there is no silent
        # fallback to another model.
        artifact_abs = confined_path(self.settings.data_dir, model.artifact_path)
        if not artifact_abs.is_file():
            raise EnzymeXError(f"model artifact missing on disk: {model.artifact_path}")
        expected_checksum = model.artifact_checksum or manifest.get("artifact_checksum")
        verify_sha256(artifact_abs, expected_checksum, label=f"model {model.model_key} artifact")
        with artifact_abs.open("rb") as handle:
            pipeline = pickle.load(handle)  # noqa: S301 - checksum-verified own artifacts only

        protein = self._resolve_protein(protein_id)
        builder = DatasetBuilder(self.session, self.settings)
        descriptors, descriptor_source = builder._descriptors_for(protein)  # noqa: SLF001
        structure = builder._structure_for(protein.id)  # noqa: SLF001
        embedding = None
        if manifest.get("embedding_model_name"):
            embedding = builder._embedding_for(  # noqa: SLF001
                protein,
                model_name=manifest["embedding_model_name"],
                expected_dim=manifest.get("embedding_dim"),
            )
        condition_features = _request_conditions(conditions or {})
        row = {
            "protein_id": protein.id,
            "publication_id": None,
            "conditions": condition_features,
            "descriptors": descriptors,
            "structure": structure,
            "embedding": embedding,
            "has_embedding": embedding is not None,
        }
        X, _ = assemble_matrix(
            [row],
            blocks=manifest.get("blocks") or [],
            descriptor_names=manifest.get("descriptor_names"),
            embedding_dim=manifest.get("embedding_dim"),
        )
        X = X.reindex(
            columns=list(manifest.get("numeric_cols") or [])
            + list(manifest.get("categorical_cols") or [])
        )
        prediction_transform = manifest.get("target_transform") or "identity"
        prediction_transform = resolve_target_transform(
            get_target(model.target_key), prediction_transform
        )
        prediction_values = predict_original_scale(
            pipeline, X, target_transform=prediction_transform
        )
        prediction = float(prediction_values[0])
        conformal = manifest.get("conformal") or {}
        half_width = conformal.get("half_width")
        lower, upper = apply_interval(prediction, half_width)
        ens_std = ensemble_std(pipeline, X)

        feature_values = {
            col: (None if pd_isna(X[col].iloc[0]) else X[col].iloc[0]) for col in X.columns
        }
        feature_values["__embedding__"] = embedding.tolist() if embedding is not None else None
        domain = assess_domain(
            feature_values,
            manifest.get("domain_reference") or {},
            expected_numeric=manifest.get("numeric_cols") or [],
        )
        warnings: list[str] = []
        if domain["status"] == "out_of_domain":
            warnings.append(
                "candidate is outside the applicability domain; prediction is extrapolation"
            )
        elif domain["status"] == "insufficient_data":
            warnings.append(
                "insufficient observed features for domain assessment; "
                "treat prediction as low-confidence"
            )
        if embedding is None and manifest.get("embedding_model_name"):
            warnings.append(
                "no cached embedding for this protein/model; embedding features were imputed"
            )
        if manifest.get("is_synthetic"):
            warnings.append(
                "model was trained on synthetic test data only; not experimental evidence"
            )

        detail = {
            "descriptor_source": descriptor_source,
            "conditions_used": condition_features,
            "domain": domain,
            "ensemble_std": ens_std,
            "warnings": warnings,
        }
        self.session.add(
            PredictionLog(
                model_id=model.id,
                target_key=model.target_key,
                protein_id=protein_id,
                prediction=prediction,
                interval_lower=lower,
                interval_upper=upper,
                domain_status=domain["status"],
                detail=detail,
            )
        )
        self.session.commit()
        return {
            "model_id": model.id,
            "model_key": model.model_key,
            "model_version": model.version,
            "model_status": model.status,
            "target_key": model.target_key,
            "unit": manifest.get("unit"),
            "protein_id": protein.id,
            "protein_accession": protein.uniprot_accession,
            "prediction": prediction,
            "interval": {
                "lower": lower,
                "upper": upper,
                "half_width": half_width,
                "alpha": conformal.get("alpha"),
                "method": conformal.get("method"),
            },
            "ensemble_std": ens_std,
            "domain": domain,
            "feature_config_id": manifest.get("feature_config_id"),
            "split_strategy": manifest.get("split_strategy"),
            "oof_metrics_at_registration": manifest.get("oof_metrics"),
            "warnings": warnings,
            "disclaimer": (
                "Computational prediction from a regression model; not experimental evidence."
            ),
        }


def pd_isna(value: Any) -> bool:
    try:
        return bool(value != value)  # NaN check without importing pandas here
    except Exception:  # noqa: BLE001
        return False


def _request_conditions(payload: dict[str, Any]) -> dict[str, Any]:
    """Map API/CLI condition inputs onto canonical v3 condition features.

    Missing inputs stay ``None`` (imputed inside fold-fit pipelines at
    training time; at prediction time the fitted imputer applies). No
    standard assay conditions are assumed.  Explicit v3 inputs are retained;
    legacy normalized inputs use the same safe fallback as v2 artifacts.
    """
    out: dict[str, Any] = {
        "temperature_c": payload.get("temperature_c"),
        "ph": payload.get("ph"),
        "duration_hours": payload.get("duration_hours"),
        "enzyme_loading_normalized": payload.get("enzyme_loading_normalized"),
        "enzyme_loading_unit": payload.get("enzyme_loading_unit"),
        "substrate_concentration_normalized": payload.get("substrate_concentration_normalized"),
        "substrate_concentration_unit": payload.get("substrate_concentration_unit"),
        "crystallinity": payload.get("crystallinity"),
        "particle_size": payload.get("particle_size"),
        "assay_method": payload.get("assay_method"),
        "material_category": payload.get("material_category"),
        "pretreatment": payload.get("pretreatment"),
        "buffer": payload.get("buffer"),
        "material_name": payload.get("material_name"),
    }
    # Preserve explicitly supplied v3 fields and their provenance as well as
    # raw fields used by the legacy conversion path below.
    for key, value in payload.items():
        out.setdefault(key, value)
    if out["duration_hours"] is None and payload.get("duration_value") is not None:
        conversion = unit_convert(
            float(payload["duration_value"]),
            payload.get("duration_unit"),
            expected_dimension="time",
        )
        if conversion.ok:
            out["duration_hours"] = conversion.normalized_value
    if out["enzyme_loading_normalized"] is None and payload.get("enzyme_loading_value") is not None:
        conversion = unit_convert(
            float(payload["enzyme_loading_value"]),
            payload.get("enzyme_loading_unit"),
        )
        if conversion.ok:
            out["enzyme_loading_normalized"] = conversion.normalized_value
            out["enzyme_loading_unit"] = conversion.canonical_unit
            out["enzyme_loading_dimension"] = conversion.dimension
            out["enzyme_loading_canonical_unit"] = conversion.canonical_unit
    if (
        out["substrate_concentration_normalized"] is None
        and payload.get("substrate_loading_value") is not None
    ):
        conversion = unit_convert(
            float(payload["substrate_loading_value"]),
            payload.get("substrate_loading_unit"),
        )
        if conversion.ok:
            out["substrate_concentration_normalized"] = conversion.normalized_value
            out["substrate_concentration_unit"] = conversion.canonical_unit
            out["substrate_concentration_dimension"] = conversion.dimension
            out["substrate_loading_dimension"] = conversion.dimension
    return canonicalize_conditions(out)
