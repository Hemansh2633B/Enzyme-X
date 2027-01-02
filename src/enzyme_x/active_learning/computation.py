"""Computational follow-through for scored active-learning candidates.

The acquisition batch size is a ranking/shortlist setting.  It is deliberately
not used here: every candidate with a finite optimisation result is considered.
Simulation rows remain computational predictions, never experimental labels.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from enzyme_x.config import Settings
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


def submit_candidate_simulations(
    session: Session,
    candidates: list[ActiveLearningCandidate],
    *,
    settings: Settings | None = None,
    service: SimulationService | None = None,
    execute: bool = True,
    engine: str = _DEFAULT_ENGINE,
    num_samples: int = 1,
) -> list[dict[str, Any]]:
    """Submit one computational test/simulation per eligible candidate.

    There is no top-N or score cutoff.  A candidate with an invalid optimization
    result or missing required input gets an explicit outcome instead of being
    silently omitted.  By default the engine is attempted and completed/failed
    status is persisted through ``SimulationService``; ``execute=False`` queues
    the run without loading the engine.
    """

    if num_samples < 1:
        raise ValueError("num_samples must be at least one")
    engine = engine.strip().lower()
    simulation = service or SimulationService(session, settings)
    outcomes: list[dict[str, Any]] = []
    for candidate in candidates:
        score = optimization_result(candidate)
        outcome: dict[str, Any] = {
            "candidate_id": candidate.id,
            "protein_id": candidate.protein_id,
            "optimization_result": score,
            "optimization_valid": score is not None,
            "run_ids": [],
        }
        if score is None:
            outcome.update(status="invalid_optimization", error="optimization result is not finite")
            outcomes.append(outcome)
            continue
        try:
            protein = session.get(Protein, candidate.protein_id)
            if protein is None:
                raise ValueError("candidate protein no longer exists")
            structures = _structures(session, candidate)
            config = _config(engine, protein, structures, candidate, score, num_samples=num_samples)
            # A queued run may execute on another host.  Validate its inputs
            # without requiring the local engine package at submission time.
            run = simulation.submit(
                config,
                protein_identifier=candidate.protein_id,
                check_dependencies=False,
            )
            outcome["run_ids"].append(run.id)
            if execute:
                executed = simulation.execute(run.id)
                outcome["status"] = executed.status
                outcome["error"] = executed.error
            else:
                outcome["status"] = "queued"
        except Exception as exc:  # keep one failure from hiding other candidates
            outcome["status"] = "failed"
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        outcomes.append(outcome)
    return outcomes


# A descriptive alias for callers that think of this as test + simulation.
test_and_simulate_candidates = submit_candidate_simulations


__all__ = [
    "optimization_result",
    "submit_candidate_simulations",
    "test_and_simulate_candidates",
]
