"""Dataset forensics for a built prediction dataset (Sprint 8).

Computes row-level quality statistics over the modelling rows of the
latest ready dataset for a target: target distribution, per-protein /
per-publication / per-cluster counts, duplicate-observation detection,
unit-conversion consistency, condition/descriptor/structure/embedding
completeness, sequence-identity anomalies (one accession carrying
several sequences), and Tukey outlier *flags*.

Governance: extreme observations are flagged for provenance review,
never dropped or altered. If no ready dataset exists (e.g. this
sandbox's empty DB), the report says so explicitly with
``status: blocked_no_dataset`` — no numbers are invented.

Usage:
    PYTHONPATH=src python3 scripts/tpa_forensics.py --target tpa_release --out report.json
Environment: ENZYME_X_DATA_DIR / ENZYME_X_DATABASE_URL as usual.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enzyme_x.prediction.data.conditions import (  # noqa: E402
    CONDITION_CATEGORICAL_FEATURES,
    CONDITION_NUMERIC_FEATURES,
)


def _quantiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def q(frac: float) -> float:
        pos = frac * (len(ordered) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    import statistics

    return {
        "n": len(ordered),
        "min": ordered[0],
        "q1": q(0.25),
        "median": q(0.5),
        "q3": q(0.75),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
        "pstdev": statistics.pstdev(ordered) if len(ordered) > 1 else 0.0,
        "zeros": sum(1 for v in ordered if v == 0),
        "negatives": sum(1 for v in ordered if v < 0),
    }


def _count_stats(counter: Counter) -> dict[str, Any]:
    if not counter:
        return {"groups": 0}
    counts = sorted(counter.values())
    return {
        "groups": len(counter),
        "max": counts[-1],
        "median": counts[len(counts) // 2]
        if len(counts) % 2
        else (counts[len(counts) // 2 - 1] + counts[len(counts) // 2]) / 2,
        "singletons": sum(1 for c in counts if c == 1),
        "top": counter.most_common(5),
    }


def summarise_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure row-level forensics over modelling rows (testable offline)."""
    ys = [float(r["y"]) for r in rows if r.get("y") is not None]
    stats = _quantiles(ys)

    per_protein = Counter(str(r.get("protein_id")) for r in rows)
    per_publication = Counter(str(r.get("publication_id")) for r in rows)
    per_cluster = Counter(str(r.get("cluster_key") or r.get("protein_id")) for r in rows)

    # Tukey outlier flags — flagged for review, never removed.
    extremes: list[dict[str, Any]] = []
    if stats.get("n", 0) >= 4:
        iqr = stats["q3"] - stats["q1"]
        lo, hi = stats["q1"] - 1.5 * iqr, stats["q3"] + 1.5 * iqr
        for r in rows:
            y = r.get("y")
            if y is not None and (float(y) < lo or float(y) > hi):
                extremes.append(
                    {
                        "row_index": r.get("row_index"),
                        "experiment_id": r.get("experiment_id"),
                        "protein_accession": r.get("protein_accession"),
                        "publication_id": r.get("publication_id"),
                        "y": float(y),
                        "unit_raw": r.get("unit_raw"),
                        "value_raw": r.get("value_raw"),
                        "tukey_bounds": [lo, hi],
                    }
                )

    # Duplicate signatures: same protein + publication + raw endpoint/unit/
    # value + condition fingerprint surviving replicate aggregation.
    def signature(r: dict[str, Any]) -> tuple:
        conds = r.get("conditions") or {}
        cond_sig = tuple(sorted((k, str(v)) for k, v in conds.items() if v is not None))
        return (
            str(r.get("protein_id")),
            str(r.get("publication_id")),
            str(r.get("endpoint_raw")),
            str(r.get("unit_raw")),
            str(r.get("value_raw")),
            cond_sig,
        )

    sig_counts = Counter(signature(r) for r in rows)
    duplicate_groups = [
        {"signature": [str(x) for x in sig[:5]], "count": c}
        for sig, c in sig_counts.most_common()
        if c > 1
    ][:20]

    # Unit-conversion consistency: raw unit -> canonical unit/method.
    unit_pairs = Counter(
        (str(r.get("unit_raw")), str(r.get("unit_canonical")), str(r.get("conversion_method")))
        for r in rows
    )

    # Completeness of condition features.
    completeness: dict[str, float] = {}
    for name in CONDITION_NUMERIC_FEATURES + CONDITION_CATEGORICAL_FEATURES:
        present = sum(1 for r in rows if (r.get("conditions") or {}).get(name) is not None)
        completeness[name] = round(present / len(rows), 4) if rows else 0.0

    categorical_values: dict[str, list] = {}
    for name in CONDITION_CATEGORICAL_FEATURES:
        categorical_values[name] = Counter(
            str((r.get("conditions") or {}).get(name)) for r in rows
        ).most_common(10)

    # Descriptor completeness (worst first).
    descriptor_names = sorted({k for r in rows for k in (r.get("descriptors") or {})})
    descriptor_completeness = {
        name: round(
            sum(1 for r in rows if (r.get("descriptors") or {}).get(name) is not None) / len(rows),
            4,
        )
        if rows
        else 0.0
        for name in descriptor_names
    }

    # Sequence identity: accessions carrying >1 distinct sequence, and
    # distinct accessions sharing one sequence digest.
    seq_by_accession: dict[str, set] = {}
    acc_by_seq: dict[str, set] = {}
    for r in rows:
        acc, sha = r.get("protein_accession"), r.get("sequence_sha256")
        if acc and sha:
            seq_by_accession.setdefault(str(acc), set()).add(str(sha))
            acc_by_seq.setdefault(str(sha), set()).add(str(acc))
    multi_sequence_accessions = {
        acc: len(shas) for acc, shas in sorted(seq_by_accession.items()) if len(shas) > 1
    }
    shared_sequences = {
        sha: sorted(accs) for sha, accs in sorted(acc_by_seq.items()) if len(accs) > 1
    }

    structure_present = sum(1 for r in rows if r.get("structure"))
    years = [r.get("publication_year") for r in rows if r.get("publication_year")]

    return {
        "n_rows": len(rows),
        "n_proteins": len(per_protein),
        "n_publications": len({_safe(r.get("publication_id")) for r in rows}),
        "n_clusters": len(per_cluster),
        "n_distinct_sequences": len(
            {_safe(r.get("sequence_sha256")) for r in rows if r.get("sequence_sha256")}
        ),
        "rows_without_sequence_sha": sum(1 for r in rows if not r.get("sequence_sha256")),
        "target_distribution": stats,
        "tukey_extreme_flags": extremes,
        "per_protein_counts": _count_stats(per_protein),
        "per_publication_counts": _count_stats(per_publication),
        "per_cluster_counts": _count_stats(per_cluster),
        "duplicate_signature_groups": duplicate_groups,
        "duplicate_signature_group_count": sum(1 for c in sig_counts.values() if c > 1),
        "unit_conversions": [
            {"unit_raw": u, "unit_canonical": c, "method": m, "count": n}
            for (u, c, m), n in unit_pairs.most_common()
        ],
        "condition_completeness": completeness,
        "condition_categorical_values": categorical_values,
        "descriptor_completeness": dict(
            sorted(descriptor_completeness.items(), key=lambda kv: kv[1])
        ),
        "accessions_with_multiple_sequences": multi_sequence_accessions,
        "sequences_shared_by_multiple_accessions": {
            k[:12]: v for k, v in list(shared_sequences.items())[:20]
        },
        "sequences_shared_count": len(shared_sequences),
        "publication_year_coverage_rows": len(years),
        "publication_year_range": [min(years), max(years)] if years else None,
        "embedding_coverage_rows": sum(1 for r in rows if r.get("has_embedding")),
        "structure_coverage_rows": structure_present,
        "aggregation_values": dict(Counter(str(r.get("aggregation")) for r in rows)),
    }


def _safe(value: Any) -> str:
    return "" if value is None else str(value)


def build_report(target: str) -> dict[str, Any]:
    """Load latest ready dataset for target from the configured DB."""
    from enzyme_x.config import Settings
    from enzyme_x.database.models import Publication
    from enzyme_x.database.prediction_models import PredictionDataset
    from enzyme_x.database.session import create_engine_and_sessionmaker
    from enzyme_x.prediction.data.builder import load_dataset_rows

    settings = Settings()
    _engine, factory = create_engine_and_sessionmaker(settings)
    with factory() as session:
        datasets = (
            session.query(PredictionDataset)
            .filter(PredictionDataset.target_key == target)
            .order_by(PredictionDataset.version.desc())
            .all()
        )
        ready = [d for d in datasets if d.status == "ready"]
        if not ready:
            return {
                "status": "blocked_no_dataset",
                "target": target,
                "reason": "no ready dataset for target in configured database",
                "datasets_seen": [
                    {"id": str(d.id), "version": d.version, "status": d.status} for d in datasets
                ],
                "generated_at": datetime.now(UTC).isoformat(),
            }
        dataset = ready[0]
        rows = load_dataset_rows(session, settings, dataset)
        pub_ids = {str(r["publication_id"]) for r in rows if r.get("publication_id")}
        missing_year_dois = []
        if pub_ids:
            for _pub_id, doi, year in (
                session.query(Publication.id, Publication.doi, Publication.publication_year)
                .filter(Publication.id.in_(pub_ids))
                .all()
            ):
                if year is None and doi:
                    missing_year_dois.append(str(doi))
        manifest = dataset.manifest or {}
        return {
            "status": "completed",
            "target": target,
            "dataset_id": str(dataset.id),
            "dataset_version": dataset.version,
            "dataset_checksum": dataset.artifact_checksum,
            "embedding_model_name": dataset.embedding_model_name,
            "embedding_dim": dataset.embedding_dim,
            "is_synthetic": bool(dataset.is_synthetic),
            "exclusion_count": manifest.get("exclusion_count"),
            "exclusions": manifest.get("exclusions"),
            "dois_missing_publication_year": sorted(set(missing_year_dois)),
            "forensics": summarise_rows(rows),
            "generated_at": datetime.now(UTC).isoformat(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="tpa_release")
    parser.add_argument("--out", default=None, help="Write JSON report here (default: stdout).")
    args = parser.parse_args()

    try:
        report = build_report(args.target)
    except Exception as exc:  # noqa: BLE001 - honest blocker report, never fabricated numbers
        report = {
            "status": "blocked_no_dataset",
            "target": args.target,
            "reason": f"{type(exc).__name__}: {exc}",
            "generated_at": datetime.now(UTC).isoformat(),
        }
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} (status={report['status']})")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
