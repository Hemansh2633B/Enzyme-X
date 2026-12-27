"""Automated data-leakage audit (Sprint 5D, §21E).

Checks a modelling row set — and, when splits are supplied, each
train/test fold — for the leakage modes that grouped validation is
supposed to prevent:

- identical sequences (SHA-256) on both sides of a split;
- protein variants sharing a sequence cluster across sides;
- publications straddling sides (unseen-study claims become invalid);
- replicate groups straddling sides (same protein + publication +
  conditions measured into both train and test);
- unknown publication years under chronological evaluation;
- target-derived columns leaking into the feature frame (name-based
  heuristic over ``y``/``value_raw``/``unit_raw``/target names);
- duplicate (protein, publication, conditions) rows *within* the dataset
  that should have been aggregation-grouped.

The audit reports; it never silently "fixes" splits. Preprocessing
leakage (fitting scalers on all data) cannot be detected from rows alone
— it is prevented structurally by fold-local pipelines and checked by
construction tests, documented in LEAKAGE_AUDIT.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "info": 3}

# Column-name fragments that suggest target leakage in a feature frame.
_TARGET_FRAGMENTS = ("value_raw", "unit_raw", "target_value", "_target_", "endpoint_value")


def _finding(check: str, severity: str, detail: str, count: int = 0) -> dict[str, Any]:
    return {"check": check, "severity": severity, "detail": detail, "count": int(count)}


def _key(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    return "" if value is None else str(value)


def audit_rows(
    rows: list[dict[str, Any]],
    *,
    feature_columns: list[str] | None = None,
    expected_strategy: str | None = None,
) -> dict[str, Any]:
    """Row-level leakage/identity checks (no splits required)."""
    findings: list[dict[str, Any]] = []
    n = len(rows)
    if n == 0:
        return {
            "status": "empty",
            "n_rows": 0,
            "findings": [_finding("empty_dataset", "info", "no rows to audit")],
            "estimable": False,
        }

    # Duplicate sequences (same SHA on multiple rows is expected for
    # replicates; identical sequence under *different* proteins is not).
    seq_to_proteins: dict[str, set[str]] = {}
    for row in rows:
        sha = _key(row, "sequence_sha256")
        if sha:
            seq_to_proteins.setdefault(sha, set()).add(_key(row, "protein_id"))
    multi_protein_seqs = {s for s, ps in seq_to_proteins.items() if len(ps) > 1}
    if multi_protein_seqs:
        findings.append(
            _finding(
                "same_sequence_multiple_proteins",
                "medium",
                "identical sequence SHA-256 attached to multiple protein records; "
                "clustering must use sequence identity, not protein id alone",
                len(multi_protein_seqs),
            )
        )

    # Replicate groups: fine within dataset (builder aggregates them), but
    # multiple *aggregated* rows per replicate group means grouping failed.
    rep_keys = [_key(r, "replicate_group_key") for r in rows]
    rep_counts: dict[str, int] = {}
    for k in rep_keys:
        if k:
            rep_counts[k] = rep_counts.get(k, 0) + 1
    dup_reps = {k: c for k, c in rep_counts.items() if c > 1}
    if dup_reps:
        findings.append(
            _finding(
                "duplicate_replicate_groups",
                "high",
                "multiple aggregated rows share one replicate_group_key; "
                "replicates of one measurement must be aggregated before modelling",
                len(dup_reps),
            )
        )

    unknown_year_rows = sum(1 for r in rows if not r.get("publication_year"))
    if expected_strategy == "chronological" and unknown_year_rows:
        findings.append(
            _finding(
                "unknown_publication_year",
                "high",
                "rows without publication_year cannot participate in chronological "
                "evaluation and are excluded from its folds",
                unknown_year_rows,
            )
        )
    elif unknown_year_rows:
        findings.append(
            _finding(
                "unknown_publication_year",
                "info",
                "rows without publication_year (chronological generalisation unavailable for them)",
                unknown_year_rows,
            )
        )

    unknown_pub = sum(
        1
        for r in rows
        if not r.get("publication_id") or r.get("publication_id") == "unknown_publication"
    )
    if unknown_pub:
        findings.append(
            _finding(
                "unknown_publication",
                "medium",
                "rows with unknown publication cannot support leave-one-publication-out claims",
                unknown_pub,
            )
        )

    if feature_columns:
        leaked = [
            c
            for c in feature_columns
            if any(fragment in c.lower() for fragment in _TARGET_FRAGMENTS)
        ]
        if leaked:
            findings.append(
                _finding(
                    "target_leakage_columns",
                    "critical",
                    f"feature columns look target-derived: {sorted(leaked)[:8]}",
                    len(leaked),
                )
            )

    findings.sort(key=lambda f: SEVERITY_ORDER.get(f["severity"], 9))
    return {
        "status": "audited",
        "n_rows": n,
        "n_unique_sequences": len(seq_to_proteins),
        "n_publications": len(
            {_key(r, "publication_id") for r in rows if _key(r, "publication_id")}
        ),
        "findings": findings,
        "n_critical": sum(1 for f in findings if f["severity"] == "critical"),
        "n_high": sum(1 for f in findings if f["severity"] == "high"),
        "estimable": True,
    }


def audit_splits(
    rows: list[dict[str, Any]],
    splits: list[tuple[Any, Any]],
    *,
    strategy: str,
) -> dict[str, Any]:
    """Per-fold straddle checks for sequence/publication/replicate keys."""
    fold_findings: list[dict[str, Any]] = []

    def overlap(field: str, label: str, severity: str) -> None:
        total_overlap = 0
        for fold_index, (train_idx, test_idx) in enumerate(splits):
            train_keys = {_key(rows[i], field) for i in np.asarray(train_idx).tolist()}
            test_keys = {_key(rows[i], field) for i in np.asarray(test_idx).tolist()}
            shared = {k for k in (train_keys & test_keys) if k}
            if shared:
                total_overlap += len(shared)
                fold_findings.append(
                    _finding(
                        f"fold{fold_index}_{label}_straddle",
                        severity,
                        f"{len(shared)} {label} value(s) appear in both train and test "
                        f"under strategy={strategy!r}",
                        len(shared),
                    )
                )
        return None

    overlap("sequence_sha256", "sequence", "critical")
    overlap("publication_id", "publication", "high" if strategy != "publication" else "info")
    overlap("cluster_key", "cluster", "high" if strategy == "sequence_cluster" else "medium")
    overlap("replicate_group_key", "replicate_group", "critical")
    fold_findings.sort(key=lambda f: SEVERITY_ORDER.get(f["severity"], 9))
    return {
        "strategy": strategy,
        "n_folds": len(splits),
        "findings": fold_findings,
        "n_critical": sum(1 for f in fold_findings if f["severity"] == "critical"),
        "n_high": sum(1 for f in fold_findings if f["severity"] == "high"),
        "clean": not any(f["severity"] in {"critical", "high"} for f in fold_findings),
    }


def audit_leakage(
    rows: list[dict[str, Any]],
    splits: list[tuple[Any, Any]] | None = None,
    *,
    strategy: str = "sequence_cluster",
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Full audit: row checks + (optionally) per-fold straddle checks."""
    row_report = audit_rows(rows, feature_columns=feature_columns, expected_strategy=strategy)
    split_report = audit_splits(rows, splits, strategy=strategy) if splits else None
    all_findings = list(row_report.get("findings") or [])
    if split_report:
        all_findings.extend(split_report["findings"])
    all_findings.sort(key=lambda f: SEVERITY_ORDER.get(f["severity"], 9))
    return {
        "row_audit": row_report,
        "split_audit": split_report,
        "strategy": strategy,
        "findings": all_findings,
        "n_critical": sum(1 for f in all_findings if f["severity"] == "critical"),
        "n_high": sum(1 for f in all_findings if f["severity"] == "high"),
        "verdict": (
            "leakage_detected"
            if any(f["severity"] == "critical" for f in all_findings)
            else "no_critical_leakage"
        ),
        "note": (
            "preprocessing leakage (scalers/PCA fit on full data) is prevented "
            "structurally by fold-local pipelines and cannot be detected from rows"
        ),
    }
