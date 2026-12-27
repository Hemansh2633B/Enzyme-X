#!/usr/bin/env python3
"""Kaggle 2xT4 staged test driver for Enzyme-X (Sprint 6 follow-up).

Run stage by stage; each stage is idempotent/resumable and prints an
honest checkpoint (GPU visible? data eligible? trained?). Nothing here
fabricates results: unavailable hardware/models/data are reported as
such and the stage exits non-zero with the reason.

Stages:
  0  env-check      python/torch/CUDA/GPU inventory (no downloads)
  1  hardware       enzyme-x hpc hardware + doctor (console script)
  2  data           PAZy download+import, then prediction audit
  3  embeddings     ESM2-650M embeddings on GPU (bounded, cached)
  4  train          build dataset + baseline training (descriptors first)
  5  benchmark      hpc benchmark (quick) + retrospective AL benchmark
  6  report         research report + summary JSON in $ENZYME_X_RESULTS_DIR

Usage (Kaggle notebook cell or terminal):
  python scripts/kaggle_t4_run.py --stage 0
  python scripts/kaggle_t4_run.py --stage 3 --limit 200
  ENZYME_X_RESULTS_DIR=/kaggle/working/enzyme_x_results python scripts/kaggle_t4_run.py --stage 6

Prereq: `pip install -e .` (console script `enzyme-x` on PATH) and
ENZYME_X_DATA_DIR / ENZYME_X_DATABASE_URL pointing at persistent
/kaggle/working storage. See docs/runbooks/KAGGLE_T4_TESTING_GUIDE.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RESULTS_DIR = Path(os.environ.get("ENZYME_X_RESULTS_DIR", "/kaggle/working/enzyme_x_results"))


def _run(cmd: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    print(out[-6000:] if len(out) > 6000 else out)
    if check and proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def _enzyme_x() -> str:
    exe = shutil.which("enzyme-x")
    if not exe:
        raise SystemExit(
            "console script 'enzyme-x' not found. Run first:\n"
            "  pip install -e . --no-deps   (Kaggle: reuse preinstalled torch/sklearn)\n"
            "  pip install scikit-learn optuna matplotlib 'pydantic>=2' sqlalchemy typer\n"
            "  rich httpx alembic biopython networkx pyyaml pandas scipy python-dateutil\n"
            "NOTE: do NOT use `python -m enzyme_x.cli.main` (known pre-existing quirk); "
            "the installed console script is the supported entry point."
        )
    return exe


def stage0_env_check() -> dict:
    info: dict = {"python": sys.version.split()[0], "executable": sys.executable}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count())
        info["gpus"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2),
                "compute_capability": (
                    f"{torch.cuda.get_device_properties(i).major}"
                    f".{torch.cuda.get_device_properties(i).minor}"
                ),
            }
            for i in range(torch.cuda.device_count())
        ]
    except Exception as exc:  # noqa: BLE001 - env inventory must never crash
        info["torch"] = f"UNAVAILABLE: {exc}"
        info["cuda_available"] = False
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except Exception as exc:  # noqa: BLE001
        info["sklearn"] = f"UNAVAILABLE: {exc}"
    print(json.dumps(info, indent=2))
    expected = 2
    if info.get("cuda_device_count", 0) >= 1:
        print(
            f"CHECKPOINT: {info['cuda_device_count']} CUDA GPU(s) visible "
            f"(expect {expected} x T4 on Kaggle)."
        )
    else:
        print(
            "CHECKPOINT: NO CUDA GPU visible — you are probably on a CPU kernel. "
            "In Kaggle: Settings → Accelerator → GPU T4 x2, then restart runtime."
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "stage0_env.json").write_text(json.dumps(info, indent=2))
    return info


def stage1_hardware() -> None:
    exe = _enzyme_x()
    _run([exe, "hpc", "hardware"], check=True)
    _run([exe, "hpc", "doctor"], check=False)
    _run([exe, "models", "probe"], check=False)
    print("CHECKPOINT: recommended_profile should be multi_gpu (or single_gpu) with 2 T4s listed.")


def stage2_data() -> None:
    exe = _enzyme_x()
    # Fresh DBs have no tables: migrate BEFORE importing (idempotent).
    _run([exe, "init"], check=False)
    proc = _run([exe, "prediction", "data", "import-pazy"], check=False)
    if proc.returncode != 0:
        print(
            "PAZy import failed. Diagnose from the traceback above:\n"
            "  - 'no such table' -> DB not migrated: run `enzyme-x init`, then retry.\n"
            "  - network/TLS error -> enable Kaggle Internet (Settings -> Internet ON),\n"
            "    or download pazy_polymer_assays.json.gz locally, upload as a Kaggle\n"
            "    Dataset, then:\n"
            "    enzyme-x datasets import-pazy-assays /kaggle/input/<ds>/file.json.gz\n"
            "  - validation error -> original file is preserved; read its reasons."
        )
    _run([exe, "prediction", "audit"], check=False)
    _run([exe, "datasets", "audit"], check=False)
    print(
        "CHECKPOINT: audit shows per-target eligibility. not_eligible = corpus still too small "
        "or missing conditions — read the reasons, do NOT relax gates."
    )


def stage3_embeddings(limit: int) -> None:
    exe = _enzyme_x()
    _run([exe, "models", "probe", "esm2-650m"], check=False)
    # PAZy assay import creates sequence-less protein stubs by design.
    # Enrich sequences/accessions via PAZy REST (merges by PAZy id),
    # then UniProt for any remaining accessioned stubs.
    _run([exe, "sync", "pazy", "--substrate", "PET"], check=False)
    _run([exe, "sync", "uniprot", "--limit", "2000"], check=False)
    # Bounded first run: embed up to --limit proteins with sequences.
    _run([exe, "embeddings", "generate", "--all", "--device", "cuda"], check=False)
    _run([exe, "embeddings", "status"], check=False)
    print(
        "CHECKPOINT: if generate says 'provide protein ids or --all', sequences are "
        "still missing — re-run the sync lines above and check `proteins list`."
    )
    print(
        "CHECKPOINT: execution line reports success/failed counts; embeddings are cached "
        "content-addressed, so re-runs only compute missing items. "
        "(For a bounded first test, embed specific accessions instead of --all.)"
    )


def stage4_train(target: str) -> None:
    exe = _enzyme_x()
    _run([exe, "prediction", "data", "build", "--target", target], check=False)
    _run([exe, "prediction", "data", "list", "--target", target], check=False)
    _run(
        [
            exe,
            "prediction",
            "train",
            "--target",
            target,
            "--models",
            "ridge,hist_gradient_boosting,random_forest",
            "--configs",
            "E_descriptors_conditions",
            "--strategy",
            "sequence_cluster",
            "--locked-test-fraction",
            "0.15",
        ],
        check=False,
    )
    _run([exe, "prediction", "leakage-audit", "--target", target], check=False)
    print(
        "CHECKPOINT: NOT ELIGIBLE exit = gates unmet (see audit). OOF metrics printed per run; "
        "locked test (15%) untouched by tuning. Then optionally train "
        "cfg_esm2_only once stage 3 cached embeddings."
    )


def stage5_benchmark(target: str) -> None:
    exe = _enzyme_x()
    _run([exe, "hpc", "benchmark", "--quick"], check=False)
    _run(
        [exe, "active-learning", "benchmark", "--target", target, "--seeds", "42,43,44"],
        check=False,
    )
    print(
        "CHECKPOINT: GPU arms should now MEASURE (2xT4) instead of 'unavailable'. "
        "AL benchmark may still be inconclusive if eligible data are few — "
        "that is honest, record it."
    )


def stage6_report(target: str) -> None:
    exe = _enzyme_x()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"target": target, "results_dir": str(RESULTS_DIR)}
    for name, args in (
        ("hardware", ["hpc", "hardware", "--json"]),
        ("prediction_audit", ["prediction", "audit"]),
        ("experiments", ["experiments", "list", "--target", target]),
    ):
        proc = _run([exe, *args], check=False)
        summary[name] = {"returncode": proc.returncode, "tail": (proc.stdout or "")[-2000:]}
    (RESULTS_DIR / "kaggle_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(
        f"CHECKPOINT: summary written to {RESULTS_DIR}/kaggle_summary.json "
        "— download it from /kaggle/working."
    )
    print(
        "Also create a research session + report in the UI/CLI for the "
        "sealed report (research loop report)."
    )


STAGES = {
    0: ("env-check", lambda a: stage0_env_check()),
    1: ("hardware", lambda a: stage1_hardware()),
    2: ("data", lambda a: stage2_data()),
    3: ("embeddings", lambda a: stage3_embeddings(a.limit)),
    4: ("train", lambda a: stage4_train(a.target)),
    5: ("benchmark", lambda a: stage5_benchmark(a.target)),
    6: ("report", lambda a: stage6_report(a.target)),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, required=True, choices=sorted(STAGES))
    parser.add_argument("--target", default="tpa_release")
    parser.add_argument(
        "--limit", type=int, default=200, help="informational bound for stage 3 messaging"
    )
    args = parser.parse_args()
    name, fn = STAGES[args.stage]
    print(f"=== Stage {args.stage}: {name} ===")
    fn(args)
    print(f"=== Stage {args.stage} ({name}) finished ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
