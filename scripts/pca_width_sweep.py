#!/usr/bin/env python3
"""Offline synthetic PCA-width control for WP4.

Example:
    PYTHONPATH=src python3 scripts/pca_width_sweep.py \
      --widths 2,4,8,16,32,64,raw --n-seeds 3 --n-perm 100 --out pca_width.json

This creates no database, downloads no model, and does not evaluate a locked
test.  Its numbers describe pipeline sensitivity on simulated grouped data,
not PET hydrolases or real ESM-2 performance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enzyme_x.prediction.evaluation.controls import (  # noqa: E402
    GroupedDesign,
    pca_width_sweep,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--widths", default="2,4,8,16,32,64,raw", help="comma-separated widths or raw"
    )
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--proteins", type=int, default=41)
    parser.add_argument("--publications", type=int, default=31)
    parser.add_argument("--blocks-per-protein", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        widths: list[int | None] = [
            None if item.strip().lower() == "raw" else int(item)
            for item in args.widths.split(",")
            if item.strip()
        ]
        if not widths:
            raise ValueError("provide at least one PCA width or raw")
        design = GroupedDesign(
            n_proteins=args.proteins,
            n_publications=args.publications,
            blocks_per_protein=args.blocks_per_protein,
            embedding_dim=args.embedding_dim,
        )
        rows = pca_width_sweep(
            design=design,
            embedding_dim=args.embedding_dim,
            widths=tuple(widths),
            seed=args.seed,
            n_seeds=args.n_seeds,
            n_perm=args.n_perm,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report: dict[str, Any] = {
        "schema": "enzyme-x.pca-width-sweep/1",
        "scope": "synthetic grouped data; pipeline sensitivity only, not PET hydrolases",
        "design": design.as_dict(),
        "seed": args.seed,
        "locked_test": {"created": False, "evaluated": False},
        "rows": rows,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
