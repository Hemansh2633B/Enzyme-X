"""Dataset-facing ML operations: eligibility audit, version inspection, matrices.

These wrap the existing Phase 3 pieces — `data.audit.audit_experiments`, the target
registry's eligibility rules, `DatasetBuilder`'s stored versions, `load_dataset_rows`
and `features.matrix.assemble_matrix` — and never build or edit a dataset implicitly.

A dataset is read-only here: the audit reports what *would* qualify under the frozen
configuration instead of relaxing a threshold, and a request that tries to pass its
own thresholds is refused outright.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.database.models import Experiment
from enzyme_x.ml_operations.envelope import (
    ClaimClass,
    OperationOutcome,
    OperationStatus,
    outcome,
    unavailable,
)
from enzyme_x.ml_operations.semantics import (
    DataProvenance,
    data_provenance,
    guard_no_eligibility_override,
    provenance_note,
    target_snapshot,
)
from enzyme_x.prediction.data.audit import audit_experiments
from enzyme_x.prediction.data.builder import dataset_summary, load_dataset_rows
from enzyme_x.prediction.features.groups import (
    BLOCK_CONDITIONS,
    BLOCK_DESCRIPTORS,
    BLOCK_EMBEDDING,
    BLOCK_STRUCTURE,
    FEATURE_CONFIGURATIONS,
    get_feature_configuration,
    list_feature_configurations,
)
from enzyme_x.prediction.features.matrix import assemble_matrix, split_columns
from enzyme_x.prediction.targets.registry import get_target, map_endpoint, normalize_endpoint

ALL_BLOCKS: tuple[str, ...] = (
    BLOCK_CONDITIONS,
    BLOCK_DESCRIPTORS,
    BLOCK_EMBEDDING,
    BLOCK_STRUCTURE,
)
SPLIT_STRATEGIES: tuple[str, ...] = (
    "sequence_cluster",
    "protein",
    "publication",
    "chronological",
    "random",
)


# ---------------------------------------------------------------------------
# read-only frame helper
# ---------------------------------------------------------------------------


class DatasetFrame:
    """Rows + matrix for one stored dataset version, built read-only."""

    def __init__(self, *, dataset: Any, rows: list[dict[str, Any]], blocks: list[str]):
        self.dataset = dataset
        self.rows = rows
        self.blocks = [block for block in blocks if block in ALL_BLOCKS]
        self.X, self.block_columns = assemble_matrix(rows, blocks=self.blocks)
        self.columns = split_columns(self.block_columns)
        self.y = np.array([float(row["y"]) for row in rows], dtype=float)
        manifest = dataset.manifest or {}
        self.cluster_assignments: dict[str, str] = (
            manifest.get("cluster_assignments_protein_id", {}) or {}
        )
        self.is_synthetic = bool(dataset.is_synthetic)
        self.dataset_checksum = manifest.get("dataset_checksum") or dataset.artifact_checksum

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    def describe(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset.id,
            "target_key": self.dataset.target_key,
            "version": self.dataset.version,
            "dataset_checksum": self.dataset_checksum,
            "n_rows": self.n_rows,
            "blocks_requested": self.blocks,
            "blocks_present": sorted(self.block_columns),
            "n_features": int(self.X.shape[1]) if self.X is not None else 0,
            "embedding_columns": len(self.block_columns.get(BLOCK_EMBEDDING, [])),
            "is_synthetic": self.is_synthetic,
        }


def resolve_dataset(service: Any, target_key: str, dataset_id: str | None = None) -> Any:
    """One stored dataset version; never builds one as a side effect."""
    if dataset_id:
        datasets = [item for item in service.list_datasets() if item["id"] == dataset_id]
        if not datasets:
            raise EnzymeXError(f"dataset {dataset_id!r} does not exist")
        stored = service.repo.get_dataset(dataset_id)
        if stored is None:  # pragma: no cover - list/db disagree
            raise EnzymeXError(f"dataset {dataset_id!r} does not exist")
        return stored
    stored_versions = service.repo.list_datasets(target_key)
    if not stored_versions:
        raise EnzymeXError(
            f"no dataset version exists for target {target_key!r}; build one through the "
            "prediction service before asking for a matrix"
        )
    return stored_versions[0]


def present_blocks(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Feature blocks the rows actually carry (absent blocks are never zero-filled)."""
    blocks: list[str] = [BLOCK_CONDITIONS, BLOCK_DESCRIPTORS]
    if any(row.get("embedding") is not None for row in rows):
        blocks.append(BLOCK_EMBEDDING)
    if any(row.get("structure") for row in rows):
        blocks.append(BLOCK_STRUCTURE)
    return blocks


def load_frame(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    blocks: Iterable[str] | None = None,
) -> DatasetFrame:
    """Load rows and assemble the matrix with only the blocks that exist."""
    stored = resolve_dataset(service, target_key, dataset_id)
    if stored.status != "ready":
        raise EnzymeXError(
            f"dataset {stored.id} has status {stored.status!r}; a modelling frame needs a "
            "ready dataset"
        )
    rows = load_dataset_rows(service.session, service.settings, stored)
    available = present_blocks(rows)
    requested = list(blocks) if blocks else available
    unknown = [block for block in requested if block not in ALL_BLOCKS]
    if unknown:
        raise EnzymeXError(f"unknown feature blocks {unknown}; choose from {list(ALL_BLOCKS)}")
    missing = [block for block in requested if block not in available]
    if missing:
        raise EnzymeXError(
            f"feature block(s) {missing} are not present in dataset {stored.id}; rebuild the "
            "dataset with them instead of zero-filling"
        )
    return DatasetFrame(dataset=stored, rows=rows, blocks=requested)


# ---------------------------------------------------------------------------
# 1. dataset eligibility audit
# ---------------------------------------------------------------------------


def dataset_eligibility_audit(
    service: Any,
    target_key: str,
    *,
    request_fields: dict[str, Any] | None = None,
) -> OperationOutcome:
    """Read-only audit: what qualifies, what is excluded, and why.

    ``request_fields`` exists so a caller *cannot* smuggle in a threshold: any
    eligibility or target-definition field is refused before the audit runs.
    """
    guard_no_eligibility_override(request_fields or {})
    target = get_target(target_key)
    if target is None:
        return unavailable(
            "dataset.eligibility_audit",
            f"unknown prediction target {target_key!r}",
            hints=["list the enabled targets through the prediction service"],
            parameters={"target_key": target_key},
        )

    experiments = service.session.query(Experiment).order_by(Experiment.id).all()
    audit = audit_experiments(service.session)
    mapped = 0
    exclusion_reasons: Counter[str] = Counter()
    endpoint_preview: Counter[str] = Counter()
    for experiment in experiments:
        substrate_abbreviation = None
        if getattr(experiment, "substrate", None) is not None:
            substrate_abbreviation = getattr(experiment.substrate, "abbreviation", None)
        mapped_target, reason = map_endpoint(
            experiment.endpoint,
            substrate_abbreviation=substrate_abbreviation,
            material_category=experiment.material_category,
        )
        if mapped_target is not None and mapped_target.id == target.id:
            mapped += 1
            normalized = normalize_endpoint(experiment.endpoint)
            endpoint_preview[normalized or "unknown"] += 1
        else:
            exclusion_reasons[reason.split(":")[0]] += 1

    versions = service.list_datasets(target_key)
    latest = versions[0] if versions else None
    eligibility = (latest or {}).get("eligibility") or {}
    provenance = data_provenance(
        is_synthetic=(latest or {}).get("is_synthetic") if latest else None
    )
    warnings: list[str] = []
    if not versions:
        warnings.append(
            "no dataset version has been built for this target; the counts below are a "
            "read-only preview of what the frozen configuration would include"
        )
    if mapped == 0:
        warnings.append(
            "no stored experiment maps to this target under the current eligibility rules"
        )
    if provenance is DataProvenance.SYNTHETIC_FIXTURE:
        warnings.append(provenance_note(provenance))

    return outcome(
        "dataset.eligibility_audit",
        result={
            "target": target_snapshot(target),
            "target_key": target.id,
            "experiment_audit": audit,
            "mapped_experiment_count": mapped,
            "mapped_endpoints": dict(endpoint_preview.most_common(10)),
            "exclusion_reasons": dict(exclusion_reasons.most_common()),
            "dataset_versions": [item["id"] for item in versions],
            "latest_dataset": latest,
            "eligibility": eligibility,
            "frozen_thresholds": eligibility.get("thresholds") or {},
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=OperationStatus.OK,
        warnings=warnings,
        parameters={"target_key": target_key},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[item["id"] for item in versions],
        limitations=[
            "the audit reads stored records; it does not import, build or rewrite a dataset",
            "eligibility thresholds are deployment configuration and are reported, never "
            "adjusted, by this operation",
            "counts are experiment-level; the builder aggregates replicates before applying "
            "the observation gate",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": (latest or {}).get("artifact_checksum"),
        },
    )


# ---------------------------------------------------------------------------
# 2. dataset version inspection
# ---------------------------------------------------------------------------


def inspect_dataset_version(
    service: Any, *, dataset_id: str | None = None, target_key: str | None = None
) -> OperationOutcome:
    """One dataset version with checksums, exclusions, clusters and provenance."""
    if dataset_id is None and target_key is None:
        return unavailable(
            "dataset.version",
            "supply a dataset id or a target key",
            hints=["list versions first, then inspect the exact one you will train on"],
        )
    try:
        stored = resolve_dataset(service, target_key or "", dataset_id)
    except EnzymeXError as exc:
        return unavailable("dataset.version", str(exc), parameters={"dataset_id": dataset_id})
    summary = dataset_summary(stored, service.session)
    manifest = stored.manifest or {}
    provenance = data_provenance(is_synthetic=bool(stored.is_synthetic))
    exclusion_reasons = manifest.get("exclusion_reasons") or {}
    examples = (stored.summary or {}).get("exclusions") or []
    return outcome(
        "dataset.version",
        result={
            **summary,
            "dataset_checksum": manifest.get("dataset_checksum"),
            "builder_version": manifest.get("builder_version"),
            "feature_schema_version": manifest.get("feature_schema_version"),
            "clustering_method": manifest.get("clustering_method"),
            "cluster_threshold": manifest.get("cluster_threshold"),
            "cluster_count": stored.cluster_count,
            "source_checksums": manifest.get("source_checksums") or {},
            "exclusion_reasons": exclusion_reasons,
            "exclusion_examples": examples[:10],
            "target": manifest.get("target"),
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=OperationStatus.OK if stored.status == "ready" else OperationStatus.PARTIAL,
        warnings=(
            []
            if stored.status == "ready"
            else [
                f"dataset status is {stored.status!r}: "
                + "; ".join((stored.eligibility or {}).get("reasons") or ["not ready"])
            ]
        )
        + ([provenance_note(provenance)] if provenance is DataProvenance.SYNTHETIC_FIXTURE else []),
        parameters={"dataset_id": stored.id, "target_key": stored.target_key},
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[stored.id],
        checksums={
            "dataset_checksum": str(manifest.get("dataset_checksum") or ""),
            "artifact_checksum": str(stored.artifact_checksum or ""),
        },
        limitations=[
            "the checksum identifies the exact bytes a run trained on; a rebuilt version is a "
            "different dataset even at the same version number",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": manifest.get("dataset_checksum"),
        },
    )


# ---------------------------------------------------------------------------
# 3. feature-matrix construction
# ---------------------------------------------------------------------------


def build_feature_matrix(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    blocks: Sequence[str] | None = None,
) -> OperationOutcome:
    """Assemble the modelling matrix for a stored dataset version.

    Returns shape, column blocks and missingness — not the matrix itself, because a
    matrix of embedding columns is not something to stream over MCP. The block map is
    what a pipeline needs to reproduce the same columns.
    """
    try:
        frame = load_frame(service, target_key, dataset_id=dataset_id, blocks=blocks)
    except EnzymeXError as exc:
        return unavailable(
            "matrix.build",
            str(exc),
            hints=["inspect the dataset version and rebuild it with the blocks you need"],
            parameters={"target_key": target_key, "dataset_id": dataset_id},
        )
    missing_fraction = {
        block: round(float(frame.X[cols].isna().to_numpy().mean()), 4)
        for block, cols in frame.block_columns.items()
        if cols
    }
    provenance = data_provenance(is_synthetic=frame.is_synthetic)
    warnings: list[str] = []
    if missing_fraction and max(missing_fraction.values()) > 0:
        warnings.append(
            "some feature blocks carry missing values; pipelines impute inside each training "
            "fold, and absent blocks are reported rather than zero-filled"
        )
    if len(frame.rows) < 10:
        warnings.append(
            f"only {len(frame.rows)} rows: too few for a grouped split; treat any metric as "
            "plumbing evidence"
        )
    return outcome(
        "matrix.build",
        result={
            "target_key": target_key,
            **frame.describe(),
            "block_columns": dict(frame.block_columns.items()),
            "n_numeric": len(frame.columns["numeric"]),
            "n_categorical": len(frame.columns["categorical"]),
            "missing_fraction": missing_fraction,
            "categorical_columns": sorted(frame.columns["categorical"]),
            "y_summary": {
                "n": int(frame.y.size),
                "mean": float(np.mean(frame.y)) if frame.y.size else None,
                "std": float(np.std(frame.y)) if frame.y.size else None,
                "min": float(np.min(frame.y)) if frame.y.size else None,
                "max": float(np.max(frame.y)) if frame.y.size else None,
            },
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        warnings=warnings,
        parameters={
            "target_key": target_key,
            "dataset_id": frame.dataset.id,
            "blocks": frame.blocks,
        },
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[frame.dataset.id],
        checksums={"dataset_checksum": str(frame.dataset_checksum or "")},
        limitations=[
            "the matrix excludes rows the dataset builder excluded; eligibility is not "
            "re-evaluated here",
            "preprocessing (scaling, PCA, selection) belongs inside folds and is not applied",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": frame.dataset_checksum,
        },
    )


# ---------------------------------------------------------------------------
# 4. representation / feature-block ablations
# ---------------------------------------------------------------------------


def feature_block_ablations(
    service: Any,
    target_key: str,
    *,
    dataset_id: str | None = None,
    config_ids: Sequence[str] | None = None,
    max_configs: int = 6,
) -> OperationOutcome:
    """Plan a feature-block ablation matrix over the registered configurations."""
    try:
        stored = resolve_dataset(service, target_key, dataset_id)
        rows = load_dataset_rows(service.session, service.settings, stored)
    except EnzymeXError as exc:
        return unavailable(
            "matrix.ablations",
            str(exc),
            hints=["build or inspect a dataset version first"],
            parameters={"target_key": target_key, "dataset_id": dataset_id},
        )
    available = set(present_blocks(rows))
    requested = (
        list(config_ids) if config_ids else [item.id for item in list_feature_configurations()]
    )
    unknown = [config_id for config_id in requested if get_feature_configuration(config_id) is None]
    if unknown:
        return unavailable(
            "matrix.ablations",
            f"unknown feature configuration(s) {unknown}",
            hints=[f"registered configurations: {sorted(FEATURE_CONFIGURATIONS)}"],
            parameters={"target_key": target_key, "config_ids": requested},
        )
    planned: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for config_id in requested:
        config = get_feature_configuration(config_id)
        if config is None:  # pragma: no cover - guarded above
            continue
        missing = [block for block in config.blocks if block not in available]
        entry = {
            "feature_config_id": config.id,
            "name": config.name,
            "blocks": list(config.blocks),
            "missing_blocks": missing,
            "n_columns": sum(
                1 for block in config.blocks if block in {BLOCK_CONDITIONS, BLOCK_DESCRIPTORS}
            ),
        }
        if missing:
            skipped.append({**entry, "reason": f"blocks_absent_from_dataset:{missing}"})
        else:
            planned.append(entry)
        if len(planned) >= max_configs:
            break
    provenance = data_provenance(is_synthetic=bool(stored.is_synthetic))
    return outcome(
        "matrix.ablations",
        result={
            "target_key": target_key,
            "dataset_id": stored.id,
            "dataset_checksum": (stored.manifest or {}).get("dataset_checksum"),
            "available_blocks": sorted(available),
            "planned_configurations": planned,
            "skipped_configurations": skipped,
            "is_single_block_only": len({tuple(item["blocks"]) for item in planned})
            == len(planned),
            "data_provenance": provenance.value,
            "provenance_note": provenance_note(provenance),
        },
        status=OperationStatus.OK if planned else OperationStatus.PARTIAL,
        warnings=(
            [f"{len(skipped)} configuration(s) need blocks this dataset does not carry"]
            if skipped
            else []
        ),
        parameters={
            "target_key": target_key,
            "dataset_id": stored.id,
            "max_configs": max_configs,
        },
        claim_class=ClaimClass.DATABASE_ANNOTATION,
        source_ids=[stored.id],
        limitations=[
            "this is a plan: nothing is trained and no block is reconstructed",
            "an ablation over absent blocks is impossible without rebuilding the dataset",
            "compare configurations under the same split and seeds or the difference is noise",
        ],
        provenance={
            "data_provenance": provenance.value,
            "dataset_checksum": (stored.manifest or {}).get("dataset_checksum"),
        },
    )


__all__ = [
    "ALL_BLOCKS",
    "SPLIT_STRATEGIES",
    "DatasetFrame",
    "build_feature_matrix",
    "dataset_eligibility_audit",
    "feature_block_ablations",
    "inspect_dataset_version",
    "load_frame",
    "present_blocks",
    "resolve_dataset",
]
