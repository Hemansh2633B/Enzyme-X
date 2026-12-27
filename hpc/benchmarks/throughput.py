"""Synthetic throughput benchmark for the embedding shard worker.

Sequences are generated deterministically (seeded) — measurements describe
the *worker/plumbing* on this machine with the chosen model, never
biological performance. With ``--model fixture-test`` results are plumbing
throughput only and must be labelled synthetic in any report.

Usage: PYTHONPATH=src python3 hpc/benchmarks/throughput.py --n 200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from enzyme_x.hpc.worker import ShardItem, run_embedding_shards_parallel  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"


def synthetic_sequences(n: int, seed: int = 42, max_len: int = 400) -> list[ShardItem]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        length = rng.randint(50, max_len)
        seq = "".join(rng.choice(AA) for _ in range(length))
        items.append(ShardItem(item_id=f"bench-{i:05d}", sequence=seq))
    return items


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--model", default="fixture-test")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="hpc/reports/benchmark-throughput")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    items = synthetic_sequences(args.n, seed=args.seed)
    # Warm-up (excluded from timing): one tiny shard run.
    run_embedding_shards_parallel(
        items[:4], model_key=args.model, out_root=Path(args.out) / "warmup", n_workers=1
    )
    repeats = []
    for rep in range(3):
        started = time.perf_counter()
        summary = run_embedding_shards_parallel(
            items,
            model_key=args.model,
            out_root=Path(args.out) / f"rep-{rep}",
            n_workers=args.workers,
        )
        repeats.append(
            {
                "repeat": rep,
                "elapsed_seconds": time.perf_counter() - started,
                "worker_seconds": summary.get("elapsed_seconds"),
                "sequences_per_second": summary.get("sequences_per_second"),
            }
        )
    report = {
        "evidence_class": "synthetic-benchmark",
        "model": args.model,
        "n_sequences": args.n,
        "workers": args.workers,
        "seed": args.seed,
        "repeats": repeats,
        "note": (
            "Synthetic plumbing benchmark (seeded random sequences). "
            "Not a biological or model-quality result."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
