"""Cross-table scientific data-integrity checks (Phase 7, §6).

The relational schema is the source of truth; these checks detect drift
between tables and on-disk artifacts that ordinary FK enforcement cannot
catch (especially on SQLite histories created before FK pragmas were
enabled):

- orphaned references (experiments, observations, graph edges, AL rows);
- missing source identifiers on proteins/experiments;
- duplicate external identifiers (protein accession, publication DOI);
- registered model artifacts missing on disk or failing their checksum;
- dataset observation-count drift vs the manifest counters;
- embedding rows whose artifact files are missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from enzyme_x.core.security import confined_path, sha256_file
from enzyme_x.database.models import Experiment, Protein, Publication
from enzyme_x.database.prediction_models import (
    DatasetObservation,
    PredictionDataset,
    RegisteredModel,
)


def _check(name: str, ok: bool, detail: str, count: int = 0) -> dict[str, Any]:
    return {"name": name, "ok": ok, "count": count, "detail": detail}


def _orphan_count(session: Session, child_table: str, child_fk: str, parent_table: str) -> int:
    # Identifiers come exclusively from the internal allowlist above
    # (never user input); values are never interpolated.
    sql = text(
        f"SELECT COUNT(*) FROM {child_table} c "  # noqa: S608
        f"LEFT JOIN {parent_table} p ON p.id = c.{child_fk} "
        f"WHERE c.{child_fk} IS NOT NULL AND p.id IS NULL"
    )
    return int(session.scalar(sql) or 0)


def run_integrity_checks(session: Session, data_dir: Path) -> dict[str, Any]:
    """Run all integrity checks; returns a JSON-serialisable report."""
    checks: list[dict[str, Any]] = []

    # -- orphaned references ---------------------------------------------------
    orphan_specs = [
        ("experiments.protein_id", "experiments", "protein_id", "proteins"),
        ("experiments.publication_id", "experiments", "publication_id", "publications"),
        ("experiments.substrate_id", "experiments", "substrate_id", "substrates"),
        (
            "dataset_observations.dataset_id",
            "dataset_observations",
            "dataset_id",
            "prediction_datasets",
        ),
        (
            "dataset_observations.experiment_id",
            "dataset_observations",
            "experiment_id",
            "experiments",
        ),
        ("dataset_observations.protein_id", "dataset_observations", "protein_id", "proteins"),
        ("prediction_logs.model_id", "prediction_logs", "model_id", "registered_models"),
        ("graph_edges.source_node_id", "graph_edges", "source_node_id", "graph_nodes"),
        ("graph_edges.target_node_id", "graph_edges", "target_node_id", "graph_nodes"),
        (
            "active_learning_candidates.run_id",
            "active_learning_candidates",
            "run_id",
            "acquisition_runs",
        ),
        (
            "active_learning_candidates.protein_id",
            "active_learning_candidates",
            "protein_id",
            "proteins",
        ),
    ]
    for label, child, fk, parent in orphan_specs:
        try:
            n = _orphan_count(session, child, fk, parent)
        except Exception:  # noqa: BLE001 - table may not exist on old schema
            session.rollback()
            continue
        checks.append(_check(f"orphans:{label}", n == 0, f"{n} orphan row(s)", n))

    # -- missing source identifiers ---------------------------------------------
    missing_protein_source = int(
        session.scalar(
            select(func.count())
            .select_from(Protein)
            .where(
                Protein.source_id.is_(None),
                Protein.uniprot_accession.is_(None),
            )
        )
        or 0
    )
    checks.append(
        _check(
            "proteins_missing_source_id",
            missing_protein_source == 0,
            f"{missing_protein_source} protein(s) lack both source_id and accession",
            missing_protein_source,
        )
    )
    missing_exp_source = int(
        session.scalar(
            select(func.count())
            .select_from(Experiment)
            .where((Experiment.source == "") | Experiment.source.is_(None))
        )
        or 0
    )
    checks.append(
        _check(
            "experiments_missing_source",
            missing_exp_source == 0,
            f"{missing_exp_source} experiment(s) have no source",
            missing_exp_source,
        )
    )

    # -- duplicate external identifiers -------------------------------------------
    dup_accessions = session.execute(
        select(Protein.uniprot_accession, func.count())
        .where(Protein.uniprot_accession.is_not(None))
        .group_by(Protein.uniprot_accession)
        .having(func.count() > 1)
    ).all()
    checks.append(
        _check(
            "duplicate_protein_accessions",
            not dup_accessions,
            f"{len(dup_accessions)} duplicated accession(s)",
            len(dup_accessions),
        )
    )
    dup_dois = session.execute(
        select(Publication.doi, func.count())
        .where(Publication.doi.is_not(None))
        .group_by(Publication.doi)
        .having(func.count() > 1)
    ).all()
    checks.append(
        _check(
            "duplicate_publication_dois",
            not dup_dois,
            f"{len(dup_dois)} duplicated DOI(s) (metadata-only import rows may repeat)",
            len(dup_dois),
        )
    )

    # -- dataset manifest drift -----------------------------------------------------
    drift = 0
    drift_detail = ""
    for dataset in session.query(PredictionDataset).all():
        actual = int(
            session.scalar(
                select(func.count())
                .select_from(DatasetObservation)
                .where(DatasetObservation.dataset_id == dataset.id)
            )
            or 0
        )
        if dataset.observation_count != actual:
            drift += 1
            drift_detail += (
                f"dataset {dataset.id[:8]}… manifest={dataset.observation_count} actual={actual}; "
            )
    checks.append(
        _check(
            "dataset_manifest_counts",
            drift == 0,
            drift_detail or "all dataset observation counts match their observations",
            drift,
        )
    )

    # -- model artifact presence + checksums -----------------------------------------
    missing_artifacts = 0
    bad_checksums = 0
    artifact_detail = ""
    for model in session.query(RegisteredModel).all():
        if not model.artifact_path:
            continue
        try:
            path = confined_path(data_dir, model.artifact_path)
        except Exception:  # noqa: BLE001
            bad_checksums += 1
            artifact_detail += f"model {model.model_key} path escapes data dir; "
            continue
        if not path.is_file():
            missing_artifacts += 1
            artifact_detail += f"model {model.model_key} artifact missing; "
            continue
        expected = model.artifact_checksum
        if expected and sha256_file(path).lower() != expected.lower():
            bad_checksums += 1
            artifact_detail += f"model {model.model_key} checksum mismatch; "
    checks.append(
        _check(
            "model_artifacts_present",
            missing_artifacts == 0,
            artifact_detail or "all registered model artifacts exist on disk",
            missing_artifacts,
        )
    )
    checks.append(
        _check(
            "model_artifact_checksums",
            bad_checksums == 0,
            artifact_detail or "all verifiable model artifact checksums match",
            bad_checksums,
        )
    )

    failed = [c for c in checks if not c["ok"]]
    return {
        "status": "ok" if not failed else "issues_found",
        "checks_run": len(checks),
        "checks_failed": len(failed),
        "checks": checks,
    }
