"""Milestone 7 tests: agent-controlled ML operations.

All data is SYNTHETIC software-test data (``source="synthetic_test"``) written with
relaxed eligibility gates. Every test here is plumbing evidence — that a refusal is
refused, that a label is labelled, that a report reproduces — and never a scientific
claim about PET degradation.
"""

from __future__ import annotations

import importlib.util
import random

import pytest

from enzyme_x.database.models import Experiment, Protein, Publication, Substrate
from enzyme_x.ml_operations.budget import MlBudget, enforce_budget, estimate_training_cost
from enzyme_x.ml_operations.envelope import default_ml_store
from enzyme_x.ml_operations.runs import ApprovedTrainingConfig, guard_experimental_labels
from enzyme_x.ml_operations.semantics import (
    BudgetExceeded,
    EligibilityGuardError,
    LockedTestDenied,
    MlError,
    SelectionBasis,
    build_locked_test_protocol,
)
from enzyme_x.ml_operations.service import MlOperationsService

requires_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn not installed"
)

AA = "ACDEFGHIKLMNPQRSTVWY"
TARGET = "tpa_release"


def _seed_synthetic_dataset(db, *, n_proteins: int = 9, n_pubs: int = 3, tag: str = "m7") -> None:
    rng = random.Random(7)
    substrate = Substrate(
        name=f"PET film {tag}",
        abbreviation="PET",
        material_category="polymer",
        source="synthetic_test",
    )
    db.add(substrate)
    pubs = []
    for index in range(n_pubs):
        pub = Publication(
            doi=f"10.1/m7-{tag}-{index}",
            source="synthetic_test",
            publication_year=2019 + index,
        )
        db.add(pub)
        pubs.append(pub)
    db.flush()
    for position in range(n_proteins):
        sequence = "".join(rng.choice(AA) for _ in range(120))
        protein = Protein(
            name=f"Synthetic PETase {position}",
            uniprot_accession=f"SYNM7{tag}{position:04d}",
            sequence=sequence,
            sequence_length=len(sequence),
            source="synthetic_test",
            source_id=f"synthm7-{tag}-{position}",
        )
        db.add(protein)
        db.flush()
        for replicate in range(2):
            db.add(
                Experiment(
                    protein_id=protein.id,
                    publication_id=pubs[(position + replicate) % n_pubs].id,
                    substrate_id=substrate.id,
                    material_name="PET film",
                    material_category="polymer",
                    endpoint="TPA_concentration",
                    value=0.10 * (position + 1) + 0.02 * replicate,
                    unit="mM",
                    temperature_c=50.0,
                    ph=8.0,
                    duration_value=24.0,
                    duration_unit="h",
                    enzyme_concentration_value=1.0,
                    enzyme_concentration_unit="uM",
                    substrate_properties={"crystallinity_percent": 8.0},
                    conditions={},
                    source="synthetic_test",
                    dataset_version="4.2",
                )
            )
    db.commit()


def _relaxed(settings, **overrides):
    update = {
        "prediction_min_observations": 5,
        "prediction_min_proteins": 4,
        "prediction_min_publications": 2,
        "prediction_min_clusters": 3,
    }
    update.update(overrides)
    return settings.model_copy(update=update)


def _service(db, settings, **overrides) -> MlOperationsService:
    return MlOperationsService(db, settings=_relaxed(settings, **overrides))


def _ready_dataset(service: MlOperationsService) -> str:
    built = service.prediction.build_dataset(TARGET)
    assert built["status"] == "ready", built.get("eligibility")
    return str(built["id"])


def _config(dataset_id: str, **overrides) -> dict:
    payload = {
        "target_key": TARGET,
        "dataset_id": dataset_id,
        "model_keys": ["dummy_mean"],
        "feature_config_ids": ["A_conditions_only"],
        "seeds": [42, 43],
        "split_strategy": "sequence_cluster",
        "n_splits": 3,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# guardrails
# ---------------------------------------------------------------------------


def test_eligibility_override_is_refused_by_name() -> None:
    service_guard = None  # keeps lint honest about the import below
    from enzyme_x.ml_operations.semantics import guard_no_eligibility_override

    with pytest.raises(EligibilityGuardError) as excinfo:
        guard_no_eligibility_override({"min_observations": 3, "target_key": TARGET})
    message = str(excinfo.value)
    assert "min_observations" in message
    assert "frozen configuration" in message
    assert service_guard is None


def test_eligibility_audit_refuses_thresholds_through_the_facade(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    with pytest.raises(EligibilityGuardError):
        service.dataset_eligibility_audit(TARGET, request_fields={"min_proteins": 1})


@requires_sklearn
def test_dataset_audit_and_version_are_labelled_synthetic(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)

    audit = service.dataset_eligibility_audit(TARGET)
    assert audit.status.value in {"ok", "partial"}
    assert audit.result["data_provenance"] == "synthetic_fixture"
    assert audit.result["mapped_experiment_count"] > 0
    assert audit.result["frozen_thresholds"]["min_aggregated_observations"] == 5
    assert any("synthetic" in warning.lower() for warning in audit.warnings)

    version = service.dataset_version(dataset_id=dataset_id)
    assert version.result["data_provenance"] == "synthetic_fixture"
    assert version.result["dataset_checksum"]
    assert version.result["exclusion_reasons"] is not None
    assert version.checksums["dataset_checksum"] == version.result["dataset_checksum"]


@requires_sklearn
def test_matrix_and_ablations_report_blocks_instead_of_zero_filling(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)

    matrix = service.build_matrix(TARGET, dataset_id=dataset_id)
    assert matrix.status.value == "ok"
    assert matrix.result["n_rows"] > 0
    assert matrix.result["blocks_present"]
    assert matrix.result["missing_fraction"]

    missing = service.build_matrix(
        TARGET, dataset_id=dataset_id, blocks=["conditions", "embedding"]
    )
    assert missing.status.value == "unavailable"
    assert "not present in dataset" in missing.result["reason"]

    ablations = service.feature_ablations(TARGET, dataset_id=dataset_id)
    planned = {item["feature_config_id"] for item in ablations.result["planned_configurations"]}
    skipped = {item["feature_config_id"] for item in ablations.result["skipped_configurations"]}
    assert "A_conditions_only" in planned
    assert skipped, "configurations needing absent blocks must be reported, not fabricated"
    assert all(item["missing_blocks"] for item in ablations.result["skipped_configurations"])


def test_guard_rejects_predicted_labels() -> None:
    with pytest.raises(MlError) as excinfo:
        guard_experimental_labels([{"row_index": 0, "y": 1.0, "y_source": "prediction"}])
    assert "predicted or generated labels" in str(excinfo.value)
    guard_experimental_labels([{"row_index": 0, "y": 1.0}])
    guard_experimental_labels([{"row_index": 0, "y": 1.0, "y_source": "measurement"}])


def test_training_config_rejects_unregistered_choices() -> None:
    with pytest.raises(ValueError):
        ApprovedTrainingConfig(
            target_key=TARGET,
            dataset_id="d1",
            model_keys=["not_a_model"],
            feature_config_ids=["A_conditions_only"],
        )
    with pytest.raises(ValueError):
        ApprovedTrainingConfig(
            target_key=TARGET,
            dataset_id="d1",
            model_keys=["dummy_mean"],
            feature_config_ids=["Z_nonsense"],
        )
    with pytest.raises(ValueError):
        ApprovedTrainingConfig(
            target_key=TARGET,
            dataset_id="d1",
            model_keys=["dummy_mean"],
            feature_config_ids=["A_conditions_only"],
            split_strategy="by_phase_of_moon",
        )
    config = ApprovedTrainingConfig(
        target_key=TARGET,
        dataset_id="d1",
        model_keys=["dummy_mean", "dummy_mean"],
        feature_config_ids=["A_conditions_only"],
    )
    assert config.model_keys == ["dummy_mean"]


# ---------------------------------------------------------------------------
# budget and approval
# ---------------------------------------------------------------------------


def test_budget_is_enforced_with_numbers() -> None:
    estimate = estimate_training_cost(
        models=["ridge", "random_forest"],
        feature_configs=["A_conditions_only", "E_descriptors_conditions"],
        seeds=[42, 43, 44],
        n_splits=5,
        n_rows=500,
    )
    assert estimate.runs == 12
    small = MlBudget(max_runs=3, max_models=1, max_seeds=2, max_feature_configs=1)
    with pytest.raises(BudgetExceeded) as excinfo:
        enforce_budget(small, estimate)
    message = str(excinfo.value)
    assert "12 runs > max_runs=3" in message
    enforce_budget(MlBudget(), estimate)


@requires_sklearn
def test_plan_reports_violations_and_approval_without_training(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings, ml_max_runs_per_request=2, ml_require_approval_above_runs=1)
    dataset_id = _ready_dataset(service)
    plan = service.plan_training(_config(dataset_id, seeds=[42, 43, 44]))
    assert plan.status.value == "failed"
    assert plan.result["executes_anything"] is False
    assert plan.result["budget_violations"]
    assert plan.result["approval_required"] is True
    assert service.prediction.list_runs(TARGET) == []


@requires_sklearn
def test_execute_refuses_budget_breach_and_missing_approval(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings, ml_max_runs_per_request=2, ml_require_approval_above_runs=1)
    dataset_id = _ready_dataset(service)
    with pytest.raises(BudgetExceeded):
        service.execute_training(_config(dataset_id, seeds=[42, 43, 44]))

    permissive = _service(
        db, settings, ml_require_approval_above_runs=0, ml_max_runs_per_request=10
    )
    from enzyme_x.ml_operations.semantics import ApprovalRequired

    with pytest.raises(ApprovalRequired):
        permissive.execute_training(
            _config(dataset_id, model_keys=["dummy_mean", "dummy_median"], seeds=[42])
        )
    assert permissive.prediction.list_runs(TARGET) == []


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


@requires_sklearn
def test_execute_training_records_seeds_metrics_and_report(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)

    result = service.execute_training(_config(dataset_id))
    assert result.status.value == "ok", result.warnings
    assert result.result["run_count"] == 2
    assert result.result["data_provenance"] == "synthetic_fixture"
    assert result.result["seed_runtimes_seconds"]
    assert set(result.result["metrics"]["seeds"]) == {42, 43}
    across = result.result["metrics"]["across_seeds"]["rmse"]
    assert across["n_seeds"] == 2
    assert across["std"] is not None
    assert result.result["hardware"]["cpu_count"]

    assert len(result.artifacts) == 1
    store = default_ml_store(service.settings)
    assert store.verify(result.artifacts[0])
    assert result.checksums["report_checksum"] == result.artifacts[0]["checksum"]
    assert result.result["locked_test_protocol_id"] is None

    run_id = result.result["run_ids"][0]
    inspected = service.run(run_id)
    assert inspected.status.value == "ok"
    assert inspected.result["run"]["dataset_id"] == dataset_id
    assert inspected.result["run"]["seed"] in {42, 43}
    assert inspected.result["manifest"]
    assert inspected.result["data_provenance"] == "synthetic_fixture"


@requires_sklearn
def test_training_refuses_a_dataset_the_caller_did_not_name(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    refused = service.execute_training({**_config(dataset_id), "dataset_id": "not-a-real-dataset"})
    assert refused.status.value == "unavailable"
    assert "does not exist" in refused.result["reason"]
    assert service.prediction.list_runs(TARGET) == []


# ---------------------------------------------------------------------------
# locked test
# ---------------------------------------------------------------------------


@requires_sklearn
def test_locked_test_is_denied_without_the_operator_switch(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    frozen = service.freeze_locked_test_protocol(
        TARGET,
        dataset_id=dataset_id,
        model_keys=["dummy_mean"],
        feature_config_ids=["A_conditions_only"],
    )
    assert frozen.result["use_requires_operator"] is True
    assert frozen.result["operator_locked_test_enabled"] is False
    protocol = frozen.result["protocol"]

    with pytest.raises(LockedTestDenied) as excinfo:
        service.execute_training(
            _config(dataset_id),
            locked_test_protocol=protocol,
            locked_test_checksum=protocol["protocol_id"],
        )
    assert "disabled for this deployment" in str(excinfo.value)
    assert service.prediction.list_runs(TARGET) == []


@requires_sklearn
def test_locked_test_protocol_modification_is_detected(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings, ml_locked_test_enabled=True)
    dataset_id = _ready_dataset(service)
    frozen = service.freeze_locked_test_protocol(
        TARGET,
        dataset_id=dataset_id,
        model_keys=["dummy_mean"],
        feature_config_ids=["A_conditions_only"],
    )
    protocol = dict(frozen.result["protocol"])
    protocol["seeds"] = [42]  # a field a caller might try to edit after freezing
    protocol["model_keys"] = ["ridge"]

    with pytest.raises(LockedTestDenied) as excinfo:
        service.execute_training(
            _config(dataset_id),
            locked_test_protocol=protocol,
            locked_test_checksum=protocol["protocol_id"],
        )
    assert "checksum" in str(excinfo.value)


@requires_sklearn
def test_locked_test_runs_only_with_operator_switch_and_frozen_protocol(db, settings) -> None:
    _seed_synthetic_dataset(db, n_proteins=10)
    service = _service(db, settings, ml_locked_test_enabled=True)
    dataset_id = _ready_dataset(service)
    frozen = service.freeze_locked_test_protocol(
        TARGET,
        dataset_id=dataset_id,
        model_keys=["dummy_mean"],
        feature_config_ids=["A_conditions_only"],
        locked_test_fraction=0.2,
    )
    protocol = frozen.result["protocol"]
    result = service.execute_training(
        _config(dataset_id, seeds=[42]),
        locked_test_protocol=protocol,
        locked_test_checksum=protocol["protocol_id"],
    )
    assert result.status.value == "ok", result.warnings
    assert result.result["locked_test_protocol_id"] == protocol["protocol_id"]
    detail = service.run(result.result["run_ids"][0])
    assert detail.result["locked_test_used_for_selection"] is False


def test_protocol_checksum_changes_with_content() -> None:
    first = build_locked_test_protocol(
        target_key=TARGET,
        dataset_id="d1",
        dataset_checksum="abc",
        split_strategy="sequence_cluster",
        model_keys=["dummy_mean"],
        feature_config_ids=["A_conditions_only"],
        seed=42,
        n_splits=5,
        locked_test_fraction=0.2,
    )
    second = build_locked_test_protocol(
        target_key=TARGET,
        dataset_id="d1",
        dataset_checksum="abc",
        split_strategy="sequence_cluster",
        model_keys=["dummy_mean", "ridge"],
        feature_config_ids=["A_conditions_only"],
        seed=42,
        n_splits=5,
        locked_test_fraction=0.2,
    )
    assert first.protocol_id != second.protocol_id


# ---------------------------------------------------------------------------
# leakage, calibration, domain
# ---------------------------------------------------------------------------


@requires_sklearn
def test_leakage_audit_reports_a_verdict_and_group_counts(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    audit = service.leakage_audit(TARGET, dataset_id=dataset_id, n_splits=3)
    assert audit.result["verdict"] in {"leakage_detected", "no_critical_leakage"}
    assert audit.result["group_counts"]["n_rows"] > 0
    assert "usable_for_selection" in audit.result
    assert audit.result["seed"] is not None

    bad = service.leakage_audit(TARGET, dataset_id=dataset_id, strategy="by_magic")
    assert bad.status.value == "unavailable"


@requires_sklearn
def test_leakage_failure_is_surfaced_and_blocks_selection(db, settings, monkeypatch) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)

    def _leaky(*args, **kwargs):
        return {
            "row_audit": {"duplicate_sequences": 2},
            "split_audit": {},
            "findings": [{"severity": "critical", "code": "duplicate_sequence_across_splits"}],
            "n_critical": 1,
            "n_high": 0,
            "verdict": "leakage_detected",
            "note": "injected for the test",
        }

    monkeypatch.setattr("enzyme_x.ml_operations.evaluation.audit_leakage", _leaky)
    audit = service.leakage_audit(TARGET, dataset_id=dataset_id, n_splits=3)
    assert audit.status.value == "partial"
    assert audit.result["usable_for_selection"] is False
    assert audit.result["n_critical"] == 1
    assert any("must not be used for selection" in warning for warning in audit.warnings)

    plan = service.plan(TARGET, dataset_id=dataset_id)
    assert plan.result["leakage_verdict"] == "leakage_detected"
    kinds = {item["kind"] for item in plan.result["proposals"]}
    assert "leakage_repair" in kinds
    assert "model_family_sweep" not in kinds
    assert any("fails the leakage audit" in warning for warning in plan.warnings)


@requires_sklearn
def test_uncertainty_and_domain_audits_produce_typed_outcomes(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    result = service.execute_training(_config(dataset_id, seeds=[42]))
    run_id = result.result["run_ids"][0]

    calibration = service.uncertainty(run_id)
    assert calibration.result["coverage_report"] is not None
    assert calibration.result["method_audit"]

    domain = service.domain(TARGET, dataset_id=dataset_id)
    assert domain.result["reference"]["feature_ranges"]
    assert domain.result["data_provenance"] == "synthetic_fixture"

    missing = service.domain("no_such_target")
    assert missing.status.value == "unavailable"


# ---------------------------------------------------------------------------
# comparison, replay, export
# ---------------------------------------------------------------------------


@requires_sklearn
def test_comparison_refuses_a_single_seed_claim(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    two = service.execute_training(
        _config(dataset_id, model_keys=["dummy_mean", "dummy_median"], seeds=[42])
    )
    run_a, run_b = two.result["run_ids"][:2]
    comparison = service.compare(run_a, run_b)
    assert comparison.result["champion_claim_allowed"] is False
    assert comparison.status.value == "partial"
    joined = " ".join(comparison.result["selection_violations"])
    assert "seed" in joined
    assert "baseline" in joined

    basis = SelectionBasis(
        seeds=[42, 43, 44],
        metrics=["rmse", "mae", "r2"],
        baseline_run_id=run_a,
    )
    guarded = service.compare(run_a, run_b, basis=basis)
    assert guarded.result["seed_basis"] == [42, 43, 44]
    assert guarded.result["baseline_run_id"] == run_a
    assert guarded.result["selection_violations"] == []


@requires_sklearn
def test_replay_reproduces_metrics(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    result = service.execute_training(_config(dataset_id, seeds=[42]))
    run_id = result.result["run_ids"][0]
    replay = service.replay(run_id)
    assert replay.status.value == "ok", replay.warnings
    assert replay.result["reproduced"] is True
    assert replay.result["replay_run_id"] != run_id
    assert replay.result["metric_deltas"]

    missing = service.replay("no-such-run")
    assert missing.status.value == "unavailable"


@requires_sklearn
def test_report_export_writes_a_verifiable_bundle(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    result = service.execute_training(_config(dataset_id, seeds=[42, 43]))
    export = service.export(
        result.result["run_ids"],
        title="synthetic plumbing report",
        basis=SelectionBasis(seeds=[42, 43], metrics=["rmse", "mae"], baseline_run_id=None),
    )
    assert export.status.value == "ok"
    assert export.result["data_provenance"] == "synthetic_fixture"
    assert export.result["guarded_selection"] is True
    assert export.result["bundles"]
    handle = export.artifacts[0]
    assert default_ml_store(service.settings).verify(handle)

    store = default_ml_store(service.settings)
    import json

    body = json.loads(store.read_text(handle))
    assert body["run_ids"] == result.result["run_ids"]
    assert body["provenance_note"]
    assert body["limitations"]


# ---------------------------------------------------------------------------
# active learning
# ---------------------------------------------------------------------------


@requires_sklearn
def test_active_learning_operations_are_labelled_simulations(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)

    history = service.acquisition_history()
    assert history.result["count"] == 0

    compared = service.compare_strategies()
    assert compared.status.value == "unavailable"

    benchmark = service.retrospective_benchmark(target_key=TARGET, rounds=2, batch_size=2)
    assert benchmark.status.value in {"unavailable", "ok"}
    if benchmark.status.value == "unavailable":
        reason = benchmark.result.get("reason", "")
        assert "inconclusive" in reason or "could not run" in reason
    else:
        assert benchmark.result["data_provenance"] == "retrospective_simulation"
        assert benchmark.result["hidden_label_isolation"] is True


# ---------------------------------------------------------------------------
# planner and research loop
# ---------------------------------------------------------------------------


@requires_sklearn
def test_planner_is_bounded_and_proposes_baseline_first(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)
    plan = service.plan(TARGET, dataset_id=dataset_id, max_experiments=3)
    proposals = plan.result["proposals"]
    assert 1 <= len(proposals) <= 3
    assert plan.result["executes_anything"] is False
    kinds = [item["kind"] for item in proposals]
    assert "baseline" in kinds
    assert all(item["expected_cost_minutes"] >= 0 for item in proposals)
    assert plan.result["data_provenance"] == "synthetic_fixture"
    assert plan.result["deferred_proposals"] is not None

    # A proposal is data, not an action: no runs were created by planning.
    assert service.prediction.list_runs(TARGET) == []


@requires_sklearn
def test_research_loop_reports_gaps_then_progress(db, settings) -> None:
    _seed_synthetic_dataset(db)
    service = _service(db, settings)
    dataset_id = _ready_dataset(service)

    empty = service.research_loop(TARGET, dataset_id=dataset_id)
    steps = {item["key"]: item for item in empty.result["steps"]}
    assert steps["execute"]["status"] == "gap"
    assert steps["question"]["status"] == "operator_input"
    assert empty.result["loop_complete"] is False

    trained = service.execute_training(_config(dataset_id, seeds=[42, 43]))
    detailed = service.research_loop(
        TARGET,
        dataset_id=dataset_id,
        run_ids=trained.result["run_ids"],
        hypothesis="condition features alone beat the dummy baseline",
        basis=SelectionBasis(
            seeds=[42, 43, 44],
            metrics=["rmse", "mae"],
            baseline_run_id=trained.result["run_ids"][0],
        ),
    )
    steps = {item["key"]: item for item in detailed.result["steps"]}
    assert steps["execute"]["status"] == "satisfied"
    assert steps["metrics"]["status"] == "satisfied"
    assert steps["question"]["status"] == "satisfied"
    assert len(detailed.result["steps"]) == 12


# ---------------------------------------------------------------------------
# MCP exposure
# ---------------------------------------------------------------------------


READ_ONLY_ML_TOOLS = {
    "ml.dataset_versions",
    "ml.dataset_eligibility",
    "ml.dataset_version",
    "ml.training_catalogue",
    "ml.runs",
    "ml.run",
    "ml.leakage_audit",
    "ml.uncertainty",
    "ml.domain",
    "ml.compare",
    "ml.planner",
    "ml.research_loop",
    "ml.champion",
    "ml.strategy_compare",
    "ml.acquisition_history",
    "ml.budget",
}
COMPUTE_ML_TOOLS = {
    "ml.matrix_build",
    "ml.feature_ablations",
    "ml.training_plan",
    "ml.training_execute",
    "ml.locked_test_freeze",
    "ml.experiment_replay",
    "ml.report_export",
    "ml.active_learning_benchmark",
    "ml.prioritise",
}


def test_ml_tools_are_tiered_and_complete() -> None:
    from enzyme_x.mcp.registry import ServerOptions, build_registry

    read = build_registry(ServerOptions())
    read_tools = {tool.name for tool in read.tools() if tool.server == "ml"}
    assert read_tools == READ_ONLY_ML_TOOLS
    assert not read_tools & COMPUTE_ML_TOOLS
    assert len(read.servers()) == 9

    compute = build_registry(ServerOptions(include_compute_tools=True))
    compute_tools = {tool.name for tool in compute.tools() if tool.server == "ml"}
    assert compute_tools == READ_ONLY_ML_TOOLS | COMPUTE_ML_TOOLS
    execute = next(tool for tool in compute.tools() if tool.name == "ml.training_execute")
    assert execute.permission.value == "compute"
    assert "cannot change a target definition" in " ".join(execute.limitations)


@requires_sklearn
def test_mcp_training_tool_returns_refusals_as_outcomes(db, settings) -> None:
    from enzyme_x.mcp.context import McpCallContext
    from enzyme_x.mcp.services_ml_ops import (
        MlTargetArgs,
        MlTrainingExecuteArgs,
        MlTrainingPlanArgs,
        ml_dataset_eligibility,
        ml_training_execute,
        ml_training_plan,
    )

    _seed_synthetic_dataset(db)
    service = _service(db, settings, ml_require_approval_above_runs=0)
    dataset_id = _ready_dataset(service)
    ctx = McpCallContext(settings=service.settings, db=db)

    eligibility = ml_dataset_eligibility(MlTargetArgs(target_key=TARGET), ctx)
    assert eligibility["status"] in {"ok", "partial"}
    assert eligibility["result"]["data_provenance"] == "synthetic_fixture"

    plan = ml_training_plan(MlTrainingPlanArgs(**_config(dataset_id, seeds=[42])), ctx)
    assert plan["operation"] == "training.plan"
    assert plan["result"]["executes_anything"] is False

    refused = ml_training_execute(MlTrainingExecuteArgs(**_config(dataset_id, seeds=[42])), ctx)
    assert refused["status"] == "failed"
    assert "approval_required" in refused["result"]["error"]
    assert refused["result"]["error"].count("approval") >= 1
    assert service.prediction.list_runs(TARGET) == []
