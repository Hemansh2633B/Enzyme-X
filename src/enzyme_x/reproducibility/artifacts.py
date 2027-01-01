"""Versioned dataset artifacts (WP1): export, verify and load a dataset as files.

The database is the working store; this module produces the *evidence* copy of one
``PredictionDataset``: numeric blocks in ``dataset.npz`` (``allow_pickle=False``), one table row
per aggregated observation, a checksummed ``manifest.json`` and a ``datasheet.md``.

Design rules, all asserted in ``tests/integration/test_repro_artifacts.py``:

* no object arrays and no pickle — every array is float/int/unicode;
* every field the dataset does not carry is written ``unrecorded``; nothing is imputed;
* a synthetic dataset is marked as such on the first line of its datasheet;
* tampering with any byte makes verification fail and loading refuse.

Protocol: ``docs/science/PROTOCOL_reproducibility_artifacts.md``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from enzyme_x.core.exceptions import EnzymeXError

ARTIFACT_SCHEMA = "enzyme-x.dataset-artifacts/1"
NPZ_NAME = "dataset.npz"
TABLE_STEM = "observations"
MANIFEST_NAME = "manifest.json"
DATASHEET_NAME = "datasheet.md"

# Numeric condition columns exported as a matrix; categoricals stay in the table only.
_NUMERIC_CONDITION_KEYS = (
    "temperature_c",
    "ph",
    "duration_hours",
    "enzyme_loading_normalized",
    "substrate_concentration_normalized",
)
_IDENTITY_KEYS = (
    "row_index",
    "protein_id",
    "protein_accession",
    "publication_id",
    "publication_year",
    "experiment_id",
    "sequence_sha256",
    "cluster_key",
    "replicate_group_key",
    "endpoint_raw",
    "value_raw",
    "unit_raw",
    "unit_canonical",
    "conversion_method",
    "aggregation",
    "has_embedding",
)


class ArtifactError(EnzymeXError):
    """An artifact bundle is missing, malformed or does not match its manifest."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    from enzyme_x.evaluation.runner import git_commit

    commit = git_commit()
    return commit or None


def _package_version() -> str:
    from enzyme_x import __version__

    return __version__


def _identity_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for row in rows:
        conditions = row.get("conditions") or {}
        record = {key: row.get(key) for key in _IDENTITY_KEYS}
        record["y"] = row.get("y")
        for key in _NUMERIC_CONDITION_KEYS:
            record[f"cond_{key}"] = conditions.get(key)
        # Categorical conditions are carried verbatim (strings), never encoded here.
        for key, value in sorted(conditions.items()):
            if key in _NUMERIC_CONDITION_KEYS or isinstance(value, (int, float, bool)):
                continue
            if value is None:
                continue
            record[f"cond_{key}"] = value
        table.append(record)
    return table


def pyarrow_problem() -> str | None:
    """Why a parquet table cannot be written here, or ``None`` when it can.

    ``importlib`` cannot answer this: a pyarrow that is installed but built for NumPy ≥ 2 raises
    ``ImportError`` on import ("pyarrow requires NumPy 2.0 or newer"). Reporting "not installed"
    for that case sends the reader to the wrong fix, so the probe imports it and quotes the reason.
    """

    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
    except ImportError as exc:
        message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        return message
    return None


def _write_table(table: list[dict[str, Any]], out_dir: Path, fmt: str) -> tuple[Path, str]:
    if fmt == "parquet":
        problem = pyarrow_problem()
        if problem is not None:
            raise ArtifactError(
                f"parquet requested but pyarrow cannot be used here ({problem}); "
                "install `enzyme-x[artifacts]` (pyarrow needs NumPy >= 2) "
                "or pass --table-format csv"
            )
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = out_dir / f"{TABLE_STEM}.parquet"
        columns: dict[str, list[Any]] = {}
        for record in table:
            for key, value in record.items():
                columns.setdefault(key, []).append(value)
        lengths = {len(values) for values in columns.values()}
        if len(lengths) > 1:  # pragma: no cover - defensive
            raise ArtifactError("ragged observation table")
        arrays = {key: pa.array(values) for key, values in columns.items()}
        pq.write_table(pa.table(arrays), path)
        return path, "parquet"
    path = out_dir / f"{TABLE_STEM}.csv"
    csv_columns: list[str] = []
    for record in table:
        for key in record:
            if key not in csv_columns:
                csv_columns.append(key)
    lines = [",".join(csv_columns)]
    for record in table:
        cells = []
        for key in csv_columns:
            value = record.get(key)
            cell = "" if value is None else str(value)
            cells.append(
                '"' + cell.replace('"', '""') + '"' if ("," in cell or '"' in cell) else cell
            )
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, "csv"


def _read_table(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _blocks(rows: list[dict[str, Any]], *, include_embeddings: bool) -> dict[str, Any]:
    n = len(rows)
    conditions = np.full((n, len(_NUMERIC_CONDITION_KEYS)), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        source = row.get("conditions") or {}
        for j, key in enumerate(_NUMERIC_CONDITION_KEYS):
            value = source.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                conditions[i, j] = float(value)

    descriptor_names = sorted({key for row in rows for key in (row.get("descriptors") or {})})
    descriptors = np.full((n, len(descriptor_names)), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        source = row.get("descriptors") or {}
        for j, key in enumerate(descriptor_names):
            value = source.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                descriptors[i, j] = float(value)

    payload: dict[str, Any] = {
        "y": np.asarray([row.get("y") for row in rows], dtype=np.float64),
        "row_index": np.asarray(
            [row.get("row_index") or i for i, row in enumerate(rows)], dtype=np.int64
        ),
        "conditions_numeric": conditions,
        "conditions_numeric__columns": np.asarray(list(_NUMERIC_CONDITION_KEYS), dtype=np.str_),
        "descriptors": descriptors,
        "descriptors__columns": np.asarray(descriptor_names, dtype=np.str_),
    }
    if include_embeddings:
        dims = {
            np.asarray(row["embedding"]).shape[0]
            for row in rows
            if row.get("embedding") is not None
        }
        if len(dims) > 1:
            raise ArtifactError(f"mixed embedding dimensions in one dataset: {sorted(dims)}")
        if dims:
            dim = dims.pop()
            matrix = np.full((n, dim), np.nan, dtype=np.float32)
            for i, row in enumerate(rows):
                vector = row.get("embedding")
                if vector is not None:
                    matrix[i] = np.asarray(vector, dtype=np.float32)
            payload["embeddings"] = matrix
            payload["embeddings__dim"] = np.asarray([dim], dtype=np.int64)
    return payload


def _datasheet(manifest: dict[str, Any], *, table_name: str) -> str:
    dataset = manifest["dataset"]
    counts = manifest["counts"]
    synthetic = bool(dataset.get("is_synthetic"))
    eligibility = dataset.get("eligibility") or {}
    status = dataset.get("status") or "unknown"
    exclusion = dataset.get("summary", {}).get("exclusion_reasons", {})
    lines = [
        f"# Dataset datasheet — {dataset['target_key']} v{dataset['version']}",
        "",
    ]
    if synthetic:
        lines += [
            "**SYNTHETIC — not a scientific dataset.** Generated by a test fixture; "
            "usable only to exercise the pipeline.",
            "",
        ]
    lines += [
        "## Motivation",
        f"Versioned, checksummed evidence copy of the `{dataset['target_key']}` prediction dataset",
        f"(id `{dataset['id']}`, version {dataset['version']}, status **{status}**).",
        "Producer: Enzyme-X `reproducibility.artifacts`; protocol "
        "`docs/science/PROTOCOL_reproducibility_artifacts.md`.",
        "",
        "## Composition",
        f"- Aggregated observations: **{counts['observations']}** "
        "(one row per protein × publication × normalised condition block; replicates aggregated).",
        f"- Distinct proteins: **{counts['proteins']}**; "
        f"publications: **{counts['publications']}**; "
        f"sequence clusters: **{counts['clusters']}**.",
        f"- Target: `{dataset['target_key']}`, canonical unit "
        f"`{manifest['target']['canonical_unit']}`, dimension "
        f"`{manifest['target']['dimension']}`.",
        "- Blocks exported: "
        + ", ".join(f"`{b}` {tuple(shape)}" for b, shape in manifest["blocks"].items())
        + ".",
        f"- Table file: `{table_name}`.",
        "",
        "## Collection",
        "- Source records: "
        + (", ".join(str(s) for s in dataset.get("summary", {}).get("sources", [])) or "unrecorded")
        + ".",
        f"- Aggregation method: `{dataset.get('aggregation_method')}`.",
        f"- Dataset artifact checksum (DB record): `{dataset.get('artifact_checksum')}`.",
        f"- Git commit at export: `{manifest['git_commit']}`; "
        f"package `{manifest['package_version']}`.",
        "",
        "## Preprocessing and unit rules",
        "- Original values/units are preserved per row (`value_raw`, `unit_raw`, `endpoint_raw`);",
        "  the modelled value is `y` in the canonical unit, with `conversion_method` recorded.",
        "- Unknown or dimension-mismatched units are excluded with an explicit reason;",
        "  nothing is inferred. Rate-type and per-enzyme-quantity units are separate endpoints,",
        "  never converted into a concentration.",
        "- Exclusions in this dataset (reasons → count): "
        + (
            ", ".join(f"`{k}`={v}" for k, v in sorted(exclusion.items()))
            if exclusion
            else "none recorded"
        ),
        "",
        "## Eligibility",
        f"- Status: **{status}**; "
        f"reasons: {', '.join(eligibility.get('reasons') or []) or 'none'};",
        f"- Gates in force: {json.dumps(eligibility.get('thresholds', {}), sort_keys=True)}.",
        "- Gates were **not** relaxed for this export.",
        "",
        "## Uses",
        "- Intended: reproducing a training/evaluation run that names this dataset id, version and",
        "  checksum; block ablations; external review of row provenance.",
        "- Not intended: training labels for new measurements (computational predictions are never",
        "  labels); cross-target pooling (endpoints are never merged); treating `y` as comparable",
        "  across publications without the condition columns.",
        "",
        "## Distribution and maintenance",
        "- Bundles are immutable: a correction produces a **new dataset version** and a new",
        "  bundle; rows are never edited in place.",
        "- Every file is checksummed in `manifest.json`; `verify-artifacts` re-checks them.",
        "",
        "## Non-claims",
        "- Fields this dataset does not carry are written `unrecorded`, not imputed "
        "(e.g. publication year is `unrecorded` when the source lacked it).",
        "- A bundle is the whole dataset; a run's frozen locked-test partition is **not** part",
        "  of it and must not be reconstructed by hand to peek at locked performance.",
        "- No number in this bundle is evidence that any model generalises.",
        "",
    ]
    return "\n".join(lines)


def export_dataset_artifacts(
    session: Any,
    settings: Any,
    dataset_id: str,
    out_dir: Path | str,
    *,
    table_format: str = "parquet",
    include_embeddings: bool = True,
) -> dict[str, Any]:
    """Write ``dataset.npz`` + table + ``manifest.json`` + ``datasheet.md``; return the manifest."""

    from enzyme_x.database.repositories import PredictionRepository
    from enzyme_x.prediction.data.builder import dataset_summary, load_dataset_rows
    from enzyme_x.prediction.targets.registry import get_target

    if table_format not in {"parquet", "csv"}:
        raise ArtifactError(f"unsupported table format {table_format!r}; expected parquet|csv")
    repository = PredictionRepository(session)
    dataset = repository.get_dataset(dataset_id)
    if dataset is None:
        raise ArtifactError(f"unknown dataset id {dataset_id!r}")
    rows = load_dataset_rows(session, settings, dataset)
    if not rows:
        raise ArtifactError(f"dataset {dataset_id!r} has no rows to export")
    target = get_target(dataset.target_key)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / NPZ_NAME, **_blocks(rows, include_embeddings=include_embeddings))
    table_path, table_kind = _write_table(_identity_table(rows), out, table_format)

    dataset_meta = dataset_summary(dataset, session)
    manifest: dict[str, Any] = {
        "schema": ARTIFACT_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "package_version": _package_version(),
        "git_commit": _git_commit() or "unknown",
        "table_format": table_kind,
        "dataset": dataset_meta,
        "target": {
            "id": dataset.target_key,
            "canonical_unit": target.canonical_unit if target else "unrecorded",
            "dimension": target.dimension if target else "unrecorded",
            "permitted_transformations": target.permitted_transformations if target else [],
        },
        "counts": {
            "observations": len(rows),
            "proteins": len({row.get("protein_id") for row in rows if row.get("protein_id")}),
            "publications": len(
                {row.get("publication_id") for row in rows if row.get("publication_id")}
            ),
            "clusters": len({row.get("cluster_key") for row in rows if row.get("cluster_key")}),
        },
        "scientific_use": not bool(dataset.is_synthetic),
        "unrecorded": sorted(
            {"publication_year"}
            if any(row.get("publication_year") is None for row in rows)
            else set()
        ),
        "reproduce": {
            "command": (
                f"enzyme-x prediction data export-artifacts {dataset.id} "
                f"--out {out} --table-format {table_kind}"
            ),
            "make_target": "make repro-artifacts DATASET_ID=<id> OUT=<dir>",
        },
    }
    arrays = np.load(out / NPZ_NAME, allow_pickle=False)
    manifest["blocks"] = {
        key: list(arrays[key].shape)
        for key in (
            "y",
            "conditions_numeric",
            "descriptors",
            "embeddings",
        )
        if key in arrays
    }
    arrays.close()

    (out / DATASHEET_NAME).write_text(
        _datasheet(manifest, table_name=table_path.name), encoding="utf-8"
    )
    manifest["files"] = [
        {
            "name": path.name,
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(out.iterdir())
        if path.is_file() and path.name != MANIFEST_NAME
    ]
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_artifacts(path: Path | str) -> dict[str, Any]:
    """Re-check every checksum and the NPZ's loadability; report, never repair."""

    directory = Path(path)
    manifest_path = directory / MANIFEST_NAME
    issues: list[str] = []
    if not manifest_path.exists():
        return {
            "ok": False,
            "bundle": str(directory),
            "files": [],
            "issues": [f"missing {MANIFEST_NAME}"],
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != ARTIFACT_SCHEMA:
        issues.append(f"unexpected schema {manifest.get('schema')!r}")

    files: list[dict[str, Any]] = []
    for entry in manifest.get("files", []):
        target = directory / entry["name"]
        if not target.exists():
            issues.append(f"missing file {entry['name']}")
            continue
        digest = _sha256_file(target)
        match = digest == entry["sha256"]
        files.append(
            {"name": entry["name"], "bytes": target.stat().st_size, "sha256_matches": match}
        )
        if not match:
            issues.append(f"checksum mismatch for {entry['name']}")

    npz = directory / NPZ_NAME
    if npz.exists():
        try:
            with np.load(npz, allow_pickle=False) as arrays:
                for key in ("y", "row_index"):
                    if key not in arrays:
                        issues.append(f"{NPZ_NAME} lacks required array {key!r}")
                manifest_shapes = manifest.get("blocks", {})
                for key, shape in manifest_shapes.items():
                    if key in arrays and list(arrays[key].shape) != list(shape):
                        issues.append(f"{NPZ_NAME} array {key!r} shape changed")
        except ValueError as exc:  # object dtype / pickle requested
            issues.append(f"{NPZ_NAME} is not loadable without pickle: {exc}")

    table = directory / f"{TABLE_STEM}.{manifest.get('table_format', 'parquet')}"
    if table.exists():
        try:
            rows = _read_table(table)
        except Exception as exc:  # noqa: BLE001 - report, never raise from a verifier
            issues.append(f"table {table.name} unreadable: {exc}")
            rows = []
        expected = manifest.get("counts", {}).get("observations")
        if expected is not None and len(rows) != expected:
            issues.append(f"table row count {len(rows)} != manifest {expected}")
    else:
        issues.append(f"missing table {table.name}")

    return {"ok": not issues, "bundle": str(directory), "files": files, "issues": issues}


def load_artifacts(path: Path | str) -> dict[str, Any]:
    """Verify, then return ``{"npz": {...}, "table": [...], "manifest": {...}}``."""

    directory = Path(path)
    report = verify_artifacts(directory)
    if not report["ok"]:
        raise ArtifactError("artifact bundle failed verification: " + "; ".join(report["issues"]))
    manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    with np.load(directory / NPZ_NAME, allow_pickle=False) as arrays:
        blocks = {key: arrays[key] for key in arrays.files}
    table = _read_table(directory / f"{TABLE_STEM}.{manifest['table_format']}")
    return {"npz": blocks, "table": table, "manifest": manifest}
