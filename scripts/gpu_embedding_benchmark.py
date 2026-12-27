"""Real-GPU embedding benchmark harness (Sprint 8) — currently UNVERIFIED.

Measures the existing embedding engine honestly:

* cold pass (``--force``: every identifier recomputed) — wall time,
  peak allocated GPU memory, cache created count;
* cached pass (same identifiers, no force) — wall time, cache reused
  count (proves the content-addressed cache path, not inference);
* per-device info (name, total memory, compute capability), torch/CUDA
  versions, model config (name/id/device/dtype/batch leaves);
* optional ``nvidia-smi`` utilisation sampler while runs execute.

The engine is single-device (one adapter bound to one CUDA device; no
DataParallel/DDP), so this harness benchmarks one device at a time.
A two-GPU claim requires running it twice (``--device cuda:0`` /
``cuda:1``) *and* a parallel launcher — which does not exist yet;
sequential single-device numbers must never be summed into a
multi-GPU speedup.

Without torch or CUDA the report is ``status: unavailable`` with the
reason — never estimated numbers.

Usage:
    PYTHONPATH=src python3 scripts/gpu_embedding_benchmark.py --all --device cuda:0 --out gpu.json
    PYTHONPATH=src python3 scripts/gpu_embedding_benchmark.py --identifiers P12345,Q6A0I4
Environment: ENZYME_X_DATA_DIR / ENZYME_X_DATABASE_URL as usual.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _unavailable(reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "status": "unavailable",
        "reason": reason,
        "verified": False,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    if extra:
        report.update(extra)
    return report


class _UtilSampler:
    """Best-effort nvidia-smi utilisation sampler (None if unavailable)."""

    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.device_index}",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                parts = [p.strip() for p in out.stdout.strip().split(",")]
                if len(parts) == 2:
                    self.samples.append(
                        {"util_pct": float(parts[0]), "memory_used_mib": float(parts[1])}
                    )
            except Exception:  # noqa: BLE001 - sampler is best-effort only
                return

    def __enter__(self) -> _UtilSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def _summarise_outcome(outcome: dict[str, Any], wall_s: float) -> dict[str, Any]:
    results = outcome.get("results") or []
    reused = sum(1 for r in results if isinstance(r, dict) and r.get("reused"))
    return {
        "execution_id": outcome.get("execution_id"),
        "status": outcome.get("status"),
        "wall_time_s": round(wall_s, 4),
        "input_count": outcome.get("input_count"),
        "success_count": outcome.get("success_count"),
        "failed_count": outcome.get("failed_count"),
        "cache_reused": reused,
        "cache_created_or_recomputed": len(results) - reused,
        "errors_sample": (outcome.get("errors") or [])[:5],
        "batch_plan": outcome.get("batch_plan"),
    }


def run_benchmark(
    *,
    identifiers: list[str] | None,
    all_with_sequence: bool,
    device: str,
    model_name: str | None,
) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return _unavailable(f"torch not importable: {exc}")
    if not torch.cuda.is_available():
        return _unavailable(
            "torch.cuda.is_available() is False on this host",
            {"torch_version": torch.__version__, "cuda_device_count": 0},
        )

    from enzyme_x.config import Settings
    from enzyme_x.database.session import create_engine_and_sessionmaker
    from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig
    from enzyme_x.protein_intelligence.service import ProteinIntelligenceService

    settings = Settings()
    _engine, factory = create_engine_and_sessionmaker(settings)
    index = 0
    if ":" in device:
        try:
            index = int(device.rsplit(":", 1)[1])
        except ValueError:
            index = 0
    props = torch.cuda.get_device_properties(index)
    base = {
        "verified": True,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "device_requested": device,
        "device_index": index,
        "device_name": props.name,
        "device_total_memory_mib": round(props.total_memory / 1024 / 1024),
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_gpu_parallelism_supported_by_engine": False,
        "note": (
            "Engine binds one adapter to one device; benchmark devices "
            "sequentially. No multi-GPU speedup may be claimed from this."
        ),
        "generated_at": datetime.now(UTC).isoformat(),
    }

    with factory() as session:
        service = ProteinIntelligenceService(session)
        if all_with_sequence:
            ids = [p.id for p in service.proteins_with_sequences()]
        else:
            ids = list(identifiers or [])
        if not ids:
            return {**base, "status": "blocked_no_identifiers", **_no_ids()}
        config = EmbeddingModelConfig.from_settings(settings)
        updates: dict[str, Any] = {"device": device}
        if model_name:
            updates["model_name"] = model_name
        config = config.model_copy(update=updates)
        base["model_config"] = config.as_dict()
        base["n_identifiers"] = len(ids)

        def timed(force: bool) -> tuple[dict[str, Any], float, int, list]:
            torch.cuda.reset_peak_memory_stats(index)
            started = time.perf_counter()
            with _UtilSampler(index) as sampler:
                outcome = service.generate_embeddings_batch(ids, config=config, force=force)
            wall = time.perf_counter() - started
            peak = int(torch.cuda.max_memory_allocated(index))
            return outcome, wall, peak, sampler.samples

        cold_outcome, cold_wall, cold_peak, cold_samples = timed(force=True)
        warm_outcome, warm_wall, warm_peak, warm_samples = timed(force=False)
        base.update(
            {
                "status": "completed"
                if cold_outcome.get("failed_count") == 0
                else "partial_or_failed",
                "cold_force_recompute": _summarise_outcome(cold_outcome, cold_wall)
                | {"peak_memory_allocated_mib": round(cold_peak / 1024 / 1024, 1)},
                "cached_rerun": _summarise_outcome(warm_outcome, warm_wall)
                | {"peak_memory_allocated_mib": round(warm_peak / 1024 / 1024, 1)},
                "cold_throughput_seq_per_s": round(len(ids) / cold_wall, 3) if cold_wall else None,
                "gpu_util_samples_cold": cold_samples,
                "gpu_util_samples_cached": warm_samples,
            }
        )
        return base


def _no_ids() -> dict[str, Any]:
    return {
        "reason": "no identifiers resolved (no --identifiers and no proteins with sequences)",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identifiers", default=None, help="Comma-separated ids/accessions.")
    parser.add_argument("--all", action="store_true", help="All proteins with sequences.")
    parser.add_argument("--device", default="cuda", help="cuda | cuda:N (single device).")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    identifiers = [s.strip() for s in args.identifiers.split(",")] if args.identifiers else None
    try:
        report = run_benchmark(
            identifiers=identifiers,
            all_with_sequence=bool(args.all),
            device=args.device,
            model_name=args.model_name,
        )
    except Exception as exc:  # noqa: BLE001 - report failure honestly
        report = _unavailable(f"benchmark failed: {type(exc).__name__}: {exc}")
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} (status={report.get('status')})")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
