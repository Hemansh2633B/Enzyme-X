"""Peak-RSS memory probe for the embedding worker (fixture model)."""

from __future__ import annotations

import argparse
import json
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from throughput import synthetic_sequences  # noqa: E402

from enzyme_x.hpc.worker import run_embedding_shards_parallel  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--out", default="hpc/reports/benchmark-memory")
    args = parser.parse_args()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = run_embedding_shards_parallel(
        synthetic_sequences(args.n),
        model_key="fixture-test",
        out_root=Path(args.out),
        n_workers=1,
    )
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KiB on Linux.
    print(
        json.dumps(
            {
                "evidence_class": "synthetic-benchmark",
                "model": "fixture-test",
                "n_sequences": args.n,
                "peak_rss_kib_before": before,
                "peak_rss_kib_after": after,
                "seed": 42,
            },
            indent=2,
            sort_keys=True,
        )
    )
    _ = summary
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
