"""Artifact-based embedding shard worker (Phase 7).

HPC workers must not hammer one SQLite database: each worker consumes a
JSONL of ``{"id", "sequence"}`` items, embeds in length-bucketed batches,
and writes immutable, checksummed ``.npy`` artifacts plus a JSONL manifest.
A later, centralised step ingests validated artifacts into the database.

Resume semantics: an item is reused only when its artifact exists *and*
its SHA-256 matches the recorded checksum; corrupt/partial artifacts are
recomputed. A task is never marked complete before output validation.

CLI::

    python3 -m enzyme_x.hpc.worker --input seqs.jsonl --model esmc-300m \
        --out derived/embeddings-shard0 --workers 1

With ``--workers > 1`` independent shards run in separate processes
(one adapter instance per process — the intended one-worker-per-GPU
shape); results are merged by artifact identity, not by shared DB writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from enzyme_x.hpc.hardware import discover_hardware
from enzyme_x.hpc.planning import plan_batches, shard_batches
from enzyme_x.protein_intelligence.embeddings.base import ProteinEmbeddingModel
from enzyme_x.protein_intelligence.sequence.validation import (
    normalize_sequence_for_analysis,
    sequence_sha256,
)


@dataclass
class ShardItem:
    item_id: str
    sequence: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_save_npy(path: Path, array: np.ndarray) -> str:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array, allow_pickle=False)
    tmp.replace(path)
    return _sha256_file(path)


def _existing_valid(path: Path, expected_checksum: str | None) -> bool:
    if not path.exists() or not expected_checksum:
        return False
    try:
        if _sha256_file(path) != expected_checksum:
            return False
        np.load(path, allow_pickle=False)
    except Exception:  # noqa: BLE001 - corrupt artifact => recompute
        return False
    return True


def run_embedding_shard(
    items: list[ShardItem],
    adapter: ProteinEmbeddingModel,
    out_dir: str | Path,
    *,
    max_residues_per_batch: int = 8192,
    max_batch_size: int = 32,
    n_workers: int = 1,
) -> dict[str, Any]:
    """Embed one shard sequentially in-process; returns the run manifest.

    ``n_workers`` is honoured by the multi-process entry point
    (:func:`run_embedding_shards_parallel`); inside a single worker process
    execution is deliberately sequential to avoid nested parallelism.
    """
    _ = n_workers  # one controlled inference worker per process by design
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metadata = adapter.load()
    started = time.perf_counter()

    normalized: list[str | None] = []
    digests: list[str | None] = []
    for item in items:
        norm = normalize_sequence_for_analysis(item.sequence)
        normalized.append(norm)
        digests.append(sequence_sha256(item.sequence) if norm else None)
    lengths = [len(n) if n else 0 for n in normalized]
    valid_idx = [i for i, d in enumerate(digests) if d]
    batches = plan_batches(
        [lengths[i] for i in valid_idx],
        max_residues_per_batch=max_residues_per_batch,
        max_batch_size=max_batch_size,
    )

    # Previous manifest (for resume checksums), if any.
    prior: dict[str, str] = {}
    manifest_path = out / "manifest.jsonl"
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") in {"created", "reused"} and row.get("checksum_sha256"):
                prior[str(row.get("sequence_sha256"))] = str(row["checksum_sha256"])

    rows: list[dict[str, Any]] = []
    for pos, item in enumerate(items):
        if not digests[pos]:
            rows.append({"id": item.item_id, "status": "failed", "error": "empty/invalid sequence"})
    reused = created = failed = 0
    for batch in batches:
        batch_pos = [valid_idx[i] for i in batch]
        seqs = [normalized[i] or "" for i in batch_pos]
        try:
            results = adapter.embed_batch(seqs)
        except Exception:  # noqa: BLE001 - fall back per-sequence below
            results = [adapter.embed_sequence(s) for s in seqs]
        for pos, result in zip(batch_pos, results, strict=True):
            digest = digests[pos] or ""
            artifact = out / f"{digest}.npy"
            expected = prior.get(digest)
            if _existing_valid(artifact, expected):
                reused += 1
                rows.append(
                    {
                        "id": items[pos].item_id,
                        "sequence_sha256": digest,
                        "sequence_length": lengths[pos],
                        "status": "reused",
                        "artifact": artifact.name,
                        "checksum_sha256": expected,
                        "dimension": int(np.load(artifact, allow_pickle=False).shape[0]),
                        "evidence_class": "computational",
                    }
                )
                continue
            try:
                vector = np.asarray(result.vector, dtype=np.float32)
                if vector.ndim != 1:
                    raise ValueError(f"expected 1-D pooled vector, got {vector.shape}")
                checksum = _atomic_save_npy(artifact, vector)
                if not _existing_valid(artifact, checksum):
                    raise ValueError("artifact checksum verification failed after write")
            except Exception as exc:  # noqa: BLE001 - per-item isolation
                failed += 1
                rows.append(
                    {
                        "id": items[pos].item_id,
                        "sequence_sha256": digest,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                continue
            created += 1
            rows.append(
                {
                    "id": items[pos].item_id,
                    "sequence_sha256": digest,
                    "sequence_length": lengths[pos],
                    "status": "created",
                    "artifact": artifact.name,
                    "checksum_sha256": checksum,
                    "dimension": int(vector.shape[0]),
                    "evidence_class": "computational",
                }
            )
    # Keep manifest order stable (input order) for diff-friendly artifacts.
    order = {item.item_id: i for i, item in enumerate(items)}
    rows.sort(key=lambda r: (order.get(str(r.get("id")), 10**9), str(r.get("id"))))
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    elapsed = time.perf_counter() - started
    total_residues = sum(lengths[i] for i in valid_idx)
    summary = {
        "evidence_class": "computational",
        "model": metadata.model_dump(mode="json"),
        "input_count": len(items),
        "created": created,
        "reused": reused,
        "failed": failed,
        "batch_count": len(batches),
        "max_residues_per_batch": max_residues_per_batch,
        "max_batch_size": max_batch_size,
        "total_residues": total_residues,
        "elapsed_seconds": elapsed,
        "sequences_per_second": (created + reused) / elapsed if elapsed > 0 else None,
        "residues_per_second": total_residues / elapsed if elapsed > 0 else None,
        "hardware": discover_hardware(),
        "manifest": "manifest.jsonl",
    }
    summary["failed"] = sum(1 for r in rows if r.get("status") == "failed")
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _worker_process(args: tuple[str, list[dict[str, str]], str, int, int]) -> dict[str, Any]:
    model_key, raw_items, out_dir, max_res, max_batch = args
    from enzyme_x.model_zoo.registry import create_adapter

    adapter = create_adapter(model_key)
    items = [
        ShardItem(item_id=str(r.get("id") or r.get("item_id")), sequence=str(r["sequence"]))
        for r in raw_items
    ]
    return run_embedding_shard(
        items,
        adapter,
        out_dir,
        max_residues_per_batch=max_res,
        max_batch_size=max_batch,
    )


def run_embedding_shards_parallel(
    items: list[ShardItem],
    *,
    model_key: str,
    out_root: str | Path,
    n_workers: int = 1,
    max_residues_per_batch: int = 8192,
    max_batch_size: int = 32,
) -> dict[str, Any]:
    """Shard items across worker processes (one adapter per process).

    With ``n_workers == 1`` this runs in-process via the model registry.
    Sharding is by whole length-bucketed batches (LPT), so a shard's
    artifacts are independent and resumable.
    """
    root = Path(out_root)
    lengths = [len(normalize_sequence_for_analysis(i.sequence) or "") for i in items]
    batches = plan_batches(
        lengths,
        max_residues_per_batch=max_residues_per_batch,
        max_batch_size=max_batch_size,
    )
    shards = shard_batches(batches, lengths, n_workers=n_workers)
    shard_items: list[list[ShardItem]] = [
        [items[i] for batch in worker_batches for i in batch] for worker_batches in shards
    ]
    started = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    if n_workers <= 1:
        from enzyme_x.model_zoo.registry import create_adapter

        adapter = create_adapter(model_key)
        try:
            summaries.append(
                run_embedding_shard(
                    items,
                    adapter,
                    root / "shard-0",
                    max_residues_per_batch=max_residues_per_batch,
                    max_batch_size=max_batch_size,
                )
            )
        finally:
            adapter.close()
    else:
        jobs = [
            (
                model_key,
                [asdict(i) for i in shard],
                str(root / f"shard-{w}"),
                max_residues_per_batch,
                max_batch_size,
            )
            for w, shard in enumerate(shard_items)
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_worker_process, job): w for w, job in enumerate(jobs)}
            for future in as_completed(futures):
                summaries.append(future.result())
    elapsed = time.perf_counter() - started
    combined = {
        "evidence_class": "computational",
        "model_key": model_key,
        "n_workers": n_workers,
        "input_count": len(items),
        "created": sum(int(s.get("created") or 0) for s in summaries),
        "reused": sum(int(s.get("reused") or 0) for s in summaries),
        "failed": sum(int(s.get("failed") or 0) for s in summaries),
        "elapsed_seconds": elapsed,
        "sequences_per_second": len(items) / elapsed if elapsed > 0 else None,
        "shards": [
            {
                "shard": idx,
                "created": s.get("created"),
                "reused": s.get("reused"),
                "failed": s.get("failed"),
                "elapsed_seconds": s.get("elapsed_seconds"),
            }
            for idx, s in enumerate(summaries)
        ],
        "hardware": discover_hardware(),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "combined-summary.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True), encoding="utf-8"
    )
    return combined


def load_jsonl_items(path: str | Path) -> list[ShardItem]:
    items: list[ShardItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(ShardItem(item_id=str(row["id"]), sequence=str(row.get("sequence") or "")))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enzyme-X embedding shard worker")
    parser.add_argument("--input", required=True, help="JSONL with id/sequence")
    parser.add_argument("--model", default="fixture-test", help="model registry key")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-residues-per-batch", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    items = load_jsonl_items(args.input)
    summary = run_embedding_shards_parallel(
        items,
        model_key=args.model,
        out_root=args.out,
        n_workers=args.workers,
        max_residues_per_batch=args.max_residues_per_batch,
        max_batch_size=args.max_batch_size,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
