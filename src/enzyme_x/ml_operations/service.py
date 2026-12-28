"""Facade for the ML operations layer.

One object per request: it holds the session, the settings, the prediction service and
the budget, and exposes the typed operations. Callers (MCP services, CLI, tests) use
this rather than reaching into the modules, so the guards are applied the same way
everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.ml_operations.active_learning_ops import (
    acquisition_history,
    compare_acquisition_strategies,
    prioritise_next_measurements,
    retrospective_benchmark,
)
from enzyme_x.ml_operations.budget import MlBudget
from enzyme_x.ml_operations.datasets import (
    build_feature_matrix,
    dataset_eligibility_audit,
    feature_block_ablations,
    inspect_dataset_version,
    resolve_dataset,
)
from enzyme_x.ml_operations.envelope import OperationOutcome, outcome, unavailable
from enzyme_x.ml_operations.evaluation import (
    applicability_domain,
    grouped_cv_leakage_audit,
    uncertainty_calibration,
)
from enzyme_x.ml_operations.planner import plan_experiments
from enzyme_x.ml_operations.reports import (
    champion_state,
    compare_experiments,
    export_report,
    replay_experiment,
)
from enzyme_x.ml_operations.runs import (
    Approval,
    ApprovedTrainingConfig,
    execute_training,
    inspect_run,
    list_runs,
    plan_training,
    seed_coverage,
    training_catalogue,
)
from enzyme_x.ml_operations.semantics import (
    ML_OPERATIONS_VERSION,
    LockedTestProtocol,
    SelectionBasis,
    build_locked_test_protocol,
    guard_no_eligibility_override,
)
from enzyme_x.ml_operations.workflow import research_loop_status
from enzyme_x.prediction.service import PredictionService


class MlOperationsService:
    """Typed ML operations over the existing prediction services."""

    def __init__(
        self,
        session: Any,
        settings: Any | None = None,
        *,
        prediction: PredictionService | None = None,
    ) -> None:
        self.session = session
        self.prediction = prediction or PredictionService(session, settings)
        self.settings = self.prediction.settings
        self.budget = MlBudget.from_settings(self.settings)

    # -- datasets ---------------------------------------------------------------
    def dataset_eligibility_audit(
        self, target_key: str, *, request_fields: Mapping[str, Any] | None = None
    ) -> OperationOutcome:
        return dataset_eligibility_audit(
            self.prediction, target_key, request_fields=dict(request_fields or {})
        )

    def dataset_version(
        self, *, dataset_id: str | None = None, target_key: str | None = None
    ) -> OperationOutcome:
        return inspect_dataset_version(
            self.prediction, dataset_id=dataset_id, target_key=target_key
        )

    def dataset_versions(self, *, target_key: str | None = None) -> OperationOutcome:
        rows = self.prediction.list_datasets(target_key)
        return outcome(
            "dataset.versions",
            result={"versions": rows, "count": len(rows), "target_key": target_key},
            parameters={"target_key": target_key},
            limitations=["a listing is not an eligibility decision; inspect the version you use"],
            provenance={"ml_operations_version": ML_OPERATIONS_VERSION},
        )

    def build_matrix(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        blocks: Sequence[str] | None = None,
    ) -> OperationOutcome:
        return build_feature_matrix(
            self.prediction, target_key, dataset_id=dataset_id, blocks=blocks
        )

    def feature_ablations(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        config_ids: Sequence[str] | None = None,
        max_configs: int = 6,
    ) -> OperationOutcome:
        return feature_block_ablations(
            self.prediction,
            target_key,
            dataset_id=dataset_id,
            config_ids=config_ids,
            max_configs=max_configs,
        )

    # -- training ---------------------------------------------------------------
    def training_catalogue(self, *, target_key: str | None = None) -> OperationOutcome:
        return training_catalogue(self.prediction, target_key=target_key)

    def plan_training(self, config: Mapping[str, Any]) -> OperationOutcome:
        guard_no_eligibility_override(dict(config))
        return plan_training(self.prediction, config, budget=self.budget)

    def freeze_locked_test_protocol(
        self,
        target_key: str,
        *,
        dataset_id: str,
        model_keys: Sequence[str],
        feature_config_ids: Sequence[str],
        seed: int = 42,
        n_splits: int = 5,
        locked_test_fraction: float = 0.2,
        split_strategy: str = "sequence_cluster",
        notes: str = "",
    ) -> OperationOutcome:
        """Freeze a protocol. Freezing is allowed; *using* it needs the operator switch."""
        stored = resolve_dataset(self.prediction, target_key, dataset_id)
        protocol = build_locked_test_protocol(
            target_key=target_key,
            dataset_id=stored.id,
            dataset_checksum=(stored.manifest or {}).get("dataset_checksum"),
            split_strategy=split_strategy,
            model_keys=model_keys,
            feature_config_ids=feature_config_ids,
            seed=int(seed),
            n_splits=int(n_splits),
            locked_test_fraction=float(locked_test_fraction),
            notes=notes,
        )
        return outcome(
            "locked_test.freeze",
            result={
                "protocol": protocol.model_dump(mode="json"),
                "protocol_id": protocol.protocol_id,
                "operator_locked_test_enabled": self.locked_test_operator_enabled(),
                "use_requires_operator": True,
            },
            warnings=(
                []
                if self.locked_test_operator_enabled()
                else [
                    "locked-test evaluation is disabled for this deployment; the protocol can "
                    "be frozen now and evaluated only after an operator enables it"
                ]
            ),
            parameters={
                "target_key": target_key,
                "dataset_id": stored.id,
                "seed": int(seed),
                "n_splits": int(n_splits),
            },
            limitations=[
                "a frozen protocol is a commitment: changing the model list, seeds or dataset "
                "produces a different protocol id and must be re-frozen",
                "the locked test is never used for model selection",
            ],
            provenance={
                "dataset_checksum": (stored.manifest or {}).get("dataset_checksum"),
                "protocol_id": protocol.protocol_id,
            },
        )

    def locked_test_operator_enabled(self) -> bool:
        return bool(getattr(self.settings, "ml_locked_test_enabled", False))

    def execute_training(
        self,
        config: Mapping[str, Any],
        *,
        approval: Approval | Mapping[str, Any] | None = None,
        locked_test_protocol: LockedTestProtocol | Mapping[str, Any] | None = None,
        locked_test_checksum: str | None = None,
    ) -> OperationOutcome:
        guard_no_eligibility_override(dict(config))
        return execute_training(
            self.prediction,
            config,
            budget=self.budget,
            approval=approval,
            locked_test_protocol=locked_test_protocol,
            locked_test_checksum=locked_test_checksum,
            operator_locked_test=self.locked_test_operator_enabled(),
        )

    def run(self, run_id: str) -> OperationOutcome:
        return inspect_run(self.prediction, run_id)

    def runs(self, *, target_key: str | None = None, limit: int = 50) -> OperationOutcome:
        return list_runs(self.prediction, target_key=target_key, limit=limit)

    def seed_coverage(self, target_key: str) -> dict[str, Any]:
        return seed_coverage(self.prediction, target_key=target_key)

    # -- evaluation -------------------------------------------------------------
    def leakage_audit(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        strategy: str = "sequence_cluster",
        n_splits: int = 5,
        seed: int | None = None,
    ) -> OperationOutcome:
        return grouped_cv_leakage_audit(
            self.prediction,
            target_key,
            dataset_id=dataset_id,
            strategy=strategy,
            n_splits=n_splits,
            seed=seed,
        )

    def uncertainty(self, run_id: str) -> OperationOutcome:
        return uncertainty_calibration(self.prediction, run_id)

    def domain(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        candidates: Sequence[Mapping[str, Any]] | None = None,
    ) -> OperationOutcome:
        return applicability_domain(
            self.prediction, target_key, dataset_id=dataset_id, candidates=candidates
        )

    # -- comparison and export --------------------------------------------------
    def compare(
        self,
        run_a: str,
        run_b: str,
        *,
        basis: SelectionBasis | Mapping[str, Any] | None = None,
        baseline_run_id: str | None = None,
    ) -> OperationOutcome:
        return compare_experiments(
            self.prediction,
            run_a,
            run_b,
            basis=basis,
            min_seeds=self.budget.min_seeds_for_selection,
            baseline_run_id=baseline_run_id,
        )

    def replay(self, run_id: str) -> OperationOutcome:
        return replay_experiment(self.prediction, run_id)

    def export(
        self,
        run_ids: Sequence[str],
        *,
        title: str = "ml experiment report",
        include_bundles: bool = True,
        basis: SelectionBasis | Mapping[str, Any] | None = None,
        notes: str = "",
    ) -> OperationOutcome:
        return export_report(
            self.prediction,
            run_ids,
            title=title,
            include_bundles=include_bundles,
            include_selection_basis=basis,
            notes=notes,
        )

    def champion(self, target_key: str) -> OperationOutcome:
        return champion_state(self.prediction, target_key)

    def select_champion(self, target_key: str, *, metric: str = "rmse") -> OperationOutcome:
        """Promote the best leakage-safe run, but only on an adequate basis."""
        coverage = seed_coverage(self.prediction, target_key=target_key)
        seed_counts = {len(seeds) for seeds in coverage.values()} or {0}
        min_seeds = self.budget.min_seeds_for_selection
        if max(seed_counts) < min_seeds:
            return unavailable(
                "model.select_champion",
                f"the best replicated configuration has {max(seed_counts)} seed(s); a promotion "
                f"needs at least {min_seeds}",
                hints=["replicate the leading configuration on more seeds first"],
                parameters={"target_key": target_key, "metric": metric},
            )
        try:
            promoted = self.prediction.select_champion(target_key, metric=metric)
        except EnzymeXError as exc:
            return unavailable(
                "model.select_champion",
                str(exc),
                parameters={"target_key": target_key, "metric": metric},
            )
        return outcome(
            "model.select_champion",
            result={"target_key": target_key, "metric": metric, "promoted": promoted},
            parameters={"target_key": target_key, "metric": metric},
            limitations=[
                "promotion follows a metric ranking; it does not establish scientific validity",
                "the locked test is not consulted by selection",
            ],
            provenance={"ml_operations_version": ML_OPERATIONS_VERSION},
        )

    # -- active learning --------------------------------------------------------
    def retrospective_benchmark(
        self,
        *,
        target_key: str = "tpa_release",
        strategies: Sequence[str] | None = None,
        seeds: Sequence[int] = (42, 43, 44),
        rounds: int = 4,
        batch_size: int = 3,
    ) -> OperationOutcome:
        return retrospective_benchmark(
            self.session,
            target_key=target_key,
            strategies=strategies,
            seeds=seeds,
            rounds=rounds,
            batch_size=batch_size,
        )

    def compare_strategies(
        self,
        *,
        target_key: str | None = None,
        benchmark_id: str | None = None,
    ) -> OperationOutcome:
        return compare_acquisition_strategies(
            self.session, target_key=target_key, benchmark_id=benchmark_id
        )

    def prioritise(
        self,
        *,
        target_key: str | None = None,
        strategy: str = "combined",
        batch_size: int = 10,
        seed: int = 42,
        cost_budget: float | None = None,
    ) -> OperationOutcome:
        return prioritise_next_measurements(
            self.session,
            self.settings,
            target_key=target_key,
            strategy=strategy,
            batch_size=batch_size,
            seed=seed,
            cost_budget=cost_budget,
        )

    def acquisition_history(self, *, limit: int = 20) -> OperationOutcome:
        return acquisition_history(self.session, limit=limit)

    # -- planning and workflow --------------------------------------------------
    def plan(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        max_experiments: int | None = None,
        strategy: str = "sequence_cluster",
    ) -> OperationOutcome:
        return plan_experiments(
            self.prediction,
            target_key,
            dataset_id=dataset_id,
            max_experiments=max_experiments,
            budget=self.budget,
            strategy=strategy,
        )

    def research_loop(
        self,
        target_key: str,
        *,
        dataset_id: str | None = None,
        run_ids: Sequence[str] = (),
        basis: SelectionBasis | Mapping[str, Any] | None = None,
        hypothesis: str = "",
    ) -> OperationOutcome:
        return research_loop_status(
            self.prediction,
            target_key,
            dataset_id=dataset_id,
            run_ids=run_ids,
            selection_basis=basis,
            hypothesis=hypothesis,
        )


__all__ = ["Approval", "ApprovedTrainingConfig", "MlOperationsService"]
