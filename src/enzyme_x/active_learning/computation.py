"""Governed computational follow-through for scored active-learning candidates.

Acquisition batch size is a ranking/shortlist setting, not a simulation cap.
Every candidate receives an explicit outcome.  Simulation rows remain
computational predictions, never experimental labels.

The default runtime defers execution.  Callers can explicitly queue runs with
``execute=False`` or opt into immediate execution with ``execute=True``.  A
planning dry-run never submits a simulation run.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings, get_settings
from enzyme_x.database.intelligence_models import ActiveLearningCandidate
from enzyme_x.database.models import Protein
from enzyme_x.database.protein_models import ProteinStructure
from enzyme_x.simulation.schemas import SimulationConfig
from enzyme_x.simulation.service import SimulationService

_DEFAULT_ENGINE = "bioemu"


def _finite(value: Any) -> bool:
    if value is None:
        return False
    try:
        return math.isfinite(float(str(value)))
    except (TypeError, ValueError):
        return False


def optimization_result(candidate: ActiveLearningCandidate) -> float | None:
    """Return the persisted optimization/acquisition result, if finite.

    ``combined_score`` is the normal scored-candidate representation.  The
    prediction fallback keeps records created by older callers usable.
    """

    components = candidate.components or {}
    value = (
        components.get("combined_score") if "combined_score" in components else candidate.prediction
    )
    if not _finite(value):
        return None
    return float(str(value))


def _structures(session: Session, candidate: ActiveLearningCandidate) -> list[ProteinStructure]:
    return list(
        session.query(ProteinStructure)
        .filter(ProteinStructure.protein_id == candidate.protein_id)
        .order_by(ProteinStructure.created_at, ProteinStructure.id)
        .all()
    )


def _metadata(candidate: ActiveLearningCandidate, score: float) -> dict[str, Any]:
    return {
        "protein_id": candidate.protein_id,
        "acquisition_run_id": candidate.run_id,
        "active_learning_candidate_id": candidate.id,
        "target_key": candidate.target_key,
        "optimization_result": score,
        "record_type": "computational_prediction",
        "experimental_validation": False,
        "workflow_step": "candidate_computational_test",
    }


def _config(
    engine: str,
    protein: Protein,
    structures: list[ProteinStructure],
    candidate: ActiveLearningCandidate,
    score: float,
    *,
    num_samples: int,
) -> SimulationConfig:
    """Build only inputs that actually exist; never invent docking parameters."""

    metadata = _metadata(candidate, score)
    if engine == "bioemu":
        if not protein.sequence:
            raise ValueError("BioEmu candidate simulation requires a protein sequence")
        return SimulationConfig(
            engine="bioemu",
            sequence=protein.sequence,
            num_samples=num_samples,
            metadata=metadata,
        )
    if engine == "mock":
        sequence = protein.sequence
        structure_path = None
        if not sequence and structures and structures[0].coordinate_path:
            structure_path = str(Path(structures[0].coordinate_path))
        if not sequence and structure_path is None:
            raise ValueError("mock candidate simulation requires a sequence or structure")
        return SimulationConfig(
            engine="mock",
            sequence=sequence,
            structure_path=structure_path,
            metadata=metadata,
        )
    if engine == "openmm":
        if not structures or not structures[0].coordinate_path:
            raise ValueError("OpenMM candidate simulation requires a prepared protein structure")
        # A single step is an explicit computational smoke test, not a claimed
        # equilibration or experimental validation.  Callers needing a longer
        # protocol can use the simulation API with their own configuration.
        return SimulationConfig(
            engine="openmm",
            structure_id=structures[0].id,
            steps=1,
            minimization_steps=0,
            metadata=metadata,
        )
    raise ValueError(f"unsupported default candidate simulation engine: {engine}")


def _setting(settings: Settings, name: str, default: Any) -> Any:
    return getattr(settings, name, default)


def _estimate_config(config: SimulationConfig, settings: Settings) -> dict[str, Any]:
    """Estimate planning cost from configuration, never from a fake benchmark."""

    engine = config.engine.strip().lower()
    fixed_seconds = float(_setting(settings, "simulation_estimate_fixed_seconds", 30.0))
    if engine == "bioemu":
        per_sample = float(_setting(settings, "simulation_estimate_seconds_per_sample", 60.0))
        seconds = fixed_seconds + per_sample * config.num_samples
        cost_units = 1.0 + float(config.num_samples)
    elif engine == "openmm":
        per_step = float(_setting(settings, "simulation_estimate_seconds_per_step", 0.01))
        # The AL adapter deliberately uses one smoke-test step.  Keep the
        # general formula useful for callers that construct other configs.
        steps = config.steps
        if not steps and config.simulation_length_ns:
            steps = int(config.simulation_length_ns * 1_000_000_000 / (config.timestep_fs * 1e-6))
        total_steps = max(0, steps) + max(0, config.minimization_steps)
        seconds = fixed_seconds + per_step * total_steps
        cost_units = 1.0 + total_steps / 1000.0
    elif engine == "mock":
        # Mock is a deterministic fixture, not a claim about a real engine.
        seconds = 0.0
        cost_units = 0.0
    else:
        raise ValueError(f"unsupported estimate engine: {engine}")
    if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(cost_units) or cost_units < 0:
        raise ValueError("simulation estimate must be finite and non-negative")
    return {
        "engine": engine,
        "estimated_wall_clock_seconds": round(seconds, 6),
        "estimated_cost_units": round(cost_units, 6),
        "estimate_basis": "configuration_heuristic_not_measured",
        "measured": False,
        "config_hash": config.config_hash,
    }


def estimate_candidate_simulation(
    session: Session,
    candidate: ActiveLearningCandidate,
    *,
    settings: Settings | None = None,
    engine: str = _DEFAULT_ENGINE,
    num_samples: int = 1,
) -> dict[str, Any]:
    """Return a configuration-based estimate without submitting or executing."""

    if num_samples < 1:
        raise ValueError("num_samples must be at least one")
    score = optimization_result(candidate)
    if score is None:
        raise ValueError("optimization result is not finite")
    protein = session.get(Protein, candidate.protein_id)
    if protein is None:
        raise ValueError("candidate protein no longer exists")
    config = _config(
        engine.strip().lower(),
        protein,
        _structures(session, candidate),
        candidate,
        score,
        num_samples=num_samples,
    )
    resolved_settings = settings or get_settings()
    return {
        "candidate_id": candidate.id,
        "protein_id": candidate.protein_id,
        "optimization_result": score,
        **_estimate_config(config, resolved_settings),
    }


def _cap_value(value: Any, *, name: str, integer: bool = False) -> float | int | None:
    """Resolve a cap; zero and None mean unlimited, negative values are invalid."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative number or zero")
    if value is None or value == 0:
        return None
    if integer:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer or zero")
        return value
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative number or zero") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a non-negative finite number or zero")
    return number


def _cap_reason(
    estimate: dict[str, Any],
    *,
    used_candidates: int,
    used_seconds: float,
    used_cost: float,
    max_candidates: float | int | None,
    max_estimated_seconds: float | int | None,
    max_cost_units: float | int | None,
) -> str | None:
    if max_candidates is not None and used_candidates >= max_candidates:
        return "candidate_cap"
    seconds = float(estimate["estimated_wall_clock_seconds"])
    if (
        max_estimated_seconds is not None
        and used_seconds + seconds > float(max_estimated_seconds) + 1e-9
    ):
        return "estimated_time_cap"
    cost = float(estimate["estimated_cost_units"])
    if max_cost_units is not None and used_cost + cost > float(max_cost_units) + 1e-9:
        return "estimated_cost_cap"
    return None


def _defer(outcome: dict[str, Any], reason: str, message: str) -> None:
    outcome.update(
        status="deferred",
        deferred=True,
        deferred_reason=reason,
        reason=message,
        error=None,
    )


def submit_candidate_simulations(
    session: Session,
    candidates: list[ActiveLearningCandidate],
    *,
    settings: Settings | None = None,
    service: SimulationService | None = None,
    execute: bool | None = None,
    engine: str = _DEFAULT_ENGINE,
    num_samples: int = 1,
    dry_run: bool = False,
    max_candidates: int | None = None,
    max_estimated_seconds: float | None = None,
    max_cost_units: float | None = None,
) -> list[dict[str, Any]]:
    """Plan, cap, queue, defer, or explicitly execute candidate simulations.

    ``execute=None`` uses ``settings.simulation_auto_execute`` (off by default)
    and returns deferred outcomes without creating runs.  Explicit
    ``execute=False`` retains queue-only persistence; ``execute=True`` opts into
    immediate execution.  ``dry_run=True`` returns estimates and cap decisions
    without submitting any run.  Caps are hard limits, not ranking cutoffs.
    """

    if num_samples < 1:
        raise ValueError("num_samples must be at least one")
    engine = engine.strip().lower()
    resolved_settings = settings or getattr(service, "settings", None) or get_settings()
    auto_execute = bool(_setting(resolved_settings, "simulation_auto_execute", False))
    execute_now = auto_execute if execute is None else bool(execute)
    defer_by_default = execute is None and not auto_execute
    candidate_cap = _cap_value(
        max_candidates
        if max_candidates is not None
        else _setting(resolved_settings, "simulation_max_candidates", 100),
        name="max_candidates",
        integer=True,
    )
    seconds_cap = _cap_value(
        max_estimated_seconds
        if max_estimated_seconds is not None
        else _setting(resolved_settings, "simulation_max_estimated_seconds", 3600.0),
        name="max_estimated_seconds",
    )
    cost_cap = _cap_value(
        max_cost_units
        if max_cost_units is not None
        else _setting(resolved_settings, "simulation_max_cost_units", 1000.0),
        name="max_cost_units",
    )

    simulation = service
    outcomes: list[dict[str, Any]] = []
    plans: list[tuple[ActiveLearningCandidate, SimulationConfig, dict[str, Any]] | None] = []
    # Plan everything before submitting anything.  Thus a cap can never be
    # bypassed by a later candidate or by an engine failure.
    for candidate in candidates:
        score = optimization_result(candidate)
        outcome: dict[str, Any] = {
            "candidate_id": candidate.id,
            "protein_id": candidate.protein_id,
            "optimization_result": score,
            "optimization_valid": score is not None,
            "run_ids": [],
            "estimate": None,
            "estimated_wall_clock_seconds": None,
            "estimated_cost_units": None,
            "dry_run": bool(dry_run),
            "deferred": False,
            "deferred_reason": None,
            "error": None,
        }
        outcomes.append(outcome)
        if score is None:
            outcome.update(status="invalid_optimization", error="optimization result is not finite")
            plans.append(None)
            continue
        try:
            protein = session.get(Protein, candidate.protein_id)
            if protein is None:
                raise ValueError("candidate protein no longer exists")
            config = _config(
                engine,
                protein,
                _structures(session, candidate),
                candidate,
                score,
                num_samples=num_samples,
            )
            estimate = _estimate_config(config, resolved_settings)
            if dry_run or defer_by_default:
                if simulation is None:
                    simulation = SimulationService(session, resolved_settings)
                simulation.validate(
                    config,
                    protein_identifier=candidate.protein_id,
                    check_dependencies=False,
                )
        except Exception as exc:  # keep one failure from hiding other candidates
            outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            plans.append(None)
            continue
        outcome.update(
            estimate=estimate,
            estimated_wall_clock_seconds=estimate["estimated_wall_clock_seconds"],
            estimated_cost_units=estimate["estimated_cost_units"],
        )
        plans.append((candidate, config, estimate))

    used_candidates = 0
    used_seconds = 0.0
    used_cost = 0.0
    for outcome, plan in zip(outcomes, plans, strict=True):
        if plan is None:
            continue
        candidate, config, estimate = plan
        if dry_run:
            reason = _cap_reason(
                estimate,
                used_candidates=used_candidates,
                used_seconds=used_seconds,
                used_cost=used_cost,
                max_candidates=candidate_cap,
                max_estimated_seconds=seconds_cap,
                max_cost_units=cost_cap,
            )
            if reason is not None:
                _defer(outcome, reason, "candidate exceeds the simulation planning cap")
                continue
            outcome.update(status="dry_run", reason="planning only; no simulation run submitted")
            used_candidates += 1
            used_seconds += float(estimate["estimated_wall_clock_seconds"])
            used_cost += float(estimate["estimated_cost_units"])
            continue
        if defer_by_default:
            _defer(
                outcome,
                "execution_disabled",
                "automatic execution is off; explicitly queue or opt in to execution",
            )
            continue
        reason = _cap_reason(
            estimate,
            used_candidates=used_candidates,
            used_seconds=used_seconds,
            used_cost=used_cost,
            max_candidates=candidate_cap,
            max_estimated_seconds=seconds_cap,
            max_cost_units=cost_cap,
        )
        if reason is not None:
            _defer(outcome, reason, "candidate exceeds the simulation execution cap")
            continue
        try:
            if simulation is None:
                simulation = SimulationService(session, resolved_settings)
            # A queued run may execute on another host.  Validate its inputs
            # without requiring the local engine package at submission time.
            run = simulation.submit(
                config,
                protein_identifier=candidate.protein_id,
                check_dependencies=False,
            )
            outcome["run_ids"].append(run.id)
            used_candidates += 1
            used_seconds += float(estimate["estimated_wall_clock_seconds"])
            used_cost += float(estimate["estimated_cost_units"])
            if execute_now:
                executed = simulation.execute(run.id)
                outcome["status"] = executed.status
                outcome["error"] = executed.error
            else:
                outcome["status"] = "queued"
        except Exception as exc:  # keep one failure from hiding other candidates
            outcome["status"] = "failed"
            outcome["error"] = f"{type(exc).__name__}: {exc}"
    return outcomes


# A descriptive alias for callers that think of this as test + simulation.
test_and_simulate_candidates = submit_candidate_simulations


__all__ = [
    "estimate_candidate_simulation",
    "optimization_result",
    "submit_candidate_simulations",
    "test_and_simulate_candidates",
]
