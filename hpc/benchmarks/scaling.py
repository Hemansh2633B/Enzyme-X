"""Worker-count scaling probe (fixture model, synthetic sequences).

Compares 1 vs N shard workers on identical input. Honest expectations: the
fixture model is CPU-trivial, so multi-process overhead may dominate and
scaling efficiency can be <= 1 — that is a real measurement of plumbing,
not a GPU scaling claim. GPU scaling must be measured on GPU hardware
with a real checkpoint (docs/hpc/SCALING_RESULTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from throughput import synthetic_sequences  # noqa: E402

from enzyme_x.hpc.worker import run_embedding_shards_parallel  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=240)
    parser.add_argument("--model", default="fixture-test")
    parser.add_argument("--out", default="hpc/reports/benchmark-scaling")
    args = parser.parse_args()
    items = synthetic_sequences(args.n)
    rows = []
    baseline = None
    for workers in (1, 2, 4):
        started = time.perf_counter()
        summary = run_embedding_shards_parallel(
            items,
            model_key=args.model,
            out_root=Path(args.out) / f"workers-{workers}",
            n_workers=workers,
        )
        elapsed = time.perf_counter() - started
        if baseline is None:
            baseline = elapsed
        rows.append(
            {
                "workers": workers,
                "elapsed_seconds": elapsed,
                "sequences_per_second": summary.get("sequences_per_second"),
                "speedup_vs_1": baseline / elapsed if elapsed else None,
                "efficiency": (baseline / elapsed / workers) if elapsed else None,
            }
        )
    print(
        json.dumps(
            {
                "evidence_class": "synthetic-benchmark",
                "model": args.model,
                "n_sequences": args.n,
                "rows": rows,
                "note": "Fixture-model plumbing only; not GPU scaling evidence.",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
