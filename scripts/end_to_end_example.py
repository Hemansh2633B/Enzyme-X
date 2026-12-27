"""End-to-end Enzyme-X research-loop example (Phase 9/10 demonstration).

ALL data in this demo are SYNTHETIC software-test data (seeded random
sequences, procedural fixture embeddings, invented regression targets).
Nothing here is an experimental result, and no output may be cited as PET
degradation evidence. The script demonstrates the *machinery* end to end:

1. Parse the official PAZy v4.2 example fixture and audit it.
2. Generate fixture embeddings with the HPC shard worker (2 workers).
3. Train a small regression ensemble on synthetic targets with a
   cluster-naive split (demo only — not a scientific benchmark).
4. Rank candidates with Pareto acquisition over synthetic signals.
5. Write a sealed experiment manifest.

Usage: PYTHONPATH=src python3 scripts/end_to_end_example.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from enzyme_x.active_learning.acquisition.pareto import select_pareto_batch  # noqa: E402
from enzyme_x.datasets.audit import summarize_experiments  # noqa: E402
from enzyme_x.datasets.importers.pazy_assays import parse_pazy_assay_payload  # noqa: E402
from enzyme_x.hpc.manifest import build_experiment_manifest, seal_and_write_manifest  # noqa: E402
from enzyme_x.hpc.worker import ShardItem, run_embedding_shards_parallel  # noqa: E402
from enzyme_x.prediction.models.catalog import create_estimator  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="hpc/reports/end-to-end-example")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print("[1/5] Parsing official PAZy v4.2 example fixture ...")
    payload = json.loads(
        (ROOT / "tests/fixtures/pazy_assay_example_v4_2.json").read_text(encoding="utf-8")
    )
    experiments, metadata = parse_pazy_assay_payload(payload)
    audit = summarize_experiments(experiments)
    print(f"      experiments={len(experiments)} endpoint={experiments[0].endpoint}")

    print("[2/5] Generating SYNTHETIC sequences + fixture embeddings (2 workers) ...")
    items = [
        ShardItem(
            item_id=f"synthetic-{i:03d}",
            sequence="".join(rng.choice(AA) for _ in range(rng.randint(80, 320))),
        )
        for i in range(args.n)
    ]
    summary = run_embedding_shards_parallel(
        items, model_key="fixture-test", out_root=out / "embeddings", n_workers=2
    )
    print(
        f"      created={summary['created']} reused={summary['reused']} failed={summary['failed']}"
    )

    print("[3/5] Loading fixture vectors + SYNTHETIC regression demo ...")
    from enzyme_x.model_zoo import create_adapter

    adapter = create_adapter("fixture-test")
    try:
        vectors = [
            np.asarray(r.vector, dtype=float)
            for r in adapter.embed_batch([i.sequence for i in items])
        ]
    finally:
        adapter.close()
    x = np.vstack(vectors)
    # Synthetic target: arbitrary function of the first embedding dims.
    y = x[:, 0] * 3.0 - x[:, 1] + rng.gauss(0, 0.01) * np.ones(args.n)
    split = int(0.7 * args.n)
    est = create_estimator("voting_ensemble", seed=args.seed)
    est.fit(x[:split], y[:split])
    pred = est.predict(x[split:])
    mae = float(np.mean(np.abs(y[split:] - pred)))
    print(f"      synthetic holdout MAE={mae:.4f} (demo plumbing only)")

    print("[4/5] Pareto acquisition over synthetic signals ...")
    objectives = {
        items[i].item_id: {
            "uncertainty": float(abs(y[i] - pred[i % len(pred)])),
            "novelty": float(len(items[i].sequence) / 320.0),
        }
        for i in range(args.n)
    }
    selected, details = select_pareto_batch(
        objectives, batch_size=5, keys=["uncertainty", "novelty"]
    )
    print(f"      selected={selected} fronts={details['front_sizes']}")

    print("[5/5] Writing sealed experiment manifest ...")
    manifest = build_experiment_manifest(
        experiment_id="end-to-end-example-001",
        operation="end_to_end_example",
        config={"model": "fixture-test", "n_synthetic": args.n, "workers": 2},
        dataset={"pazy_fixture": "tests/fixtures/pazy_assay_example_v4_2.json", "audit": audit},
        models=[{"key": "fixture-test", "evidence_class": "synthetic"}],
        seed=args.seed,
        outputs={"embeddings": str(out / "embeddings"), "selected_candidates": selected},
        metrics={"synthetic_holdout_mae": mae, "parser_metadata": metadata},
        warnings=["SYNTHETIC demo data only — no scientific claim."],
    )
    sealed = seal_and_write_manifest(manifest, out / "experiment-manifest.json")
    print(f"      manifest_sha256={sealed['manifest_sha256']}")
    print("DONE (synthetic demonstration only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
