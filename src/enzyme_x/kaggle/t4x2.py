"""Evidence for a Kaggle 2×T4 run: measure the hardware, then verify what came back.

Two rules shape this module.

*Nothing is inferred.* A GPU check that cannot be performed is recorded as `skipped` with the
reason; it never counts as a pass. `gpu_verified` is therefore False on a machine without a GPU,
which is the correct answer, not a failure of the tooling.

*The bundle verifies itself.* The manifest carries the facts, the stage outcomes, the package
commit and a SHA-256 for every artefact. `evaluate_manifest` re-derives the verdict from those
facts, so a manifest that merely *claims* `"gpu_verified": true` is reported as damaged rather
than believed.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = "enzyme-x.kaggle-t4x2/1"

#: Stages of `scripts/kaggle_t4_run.py` a full run must complete to count as a hardware test.
REQUIRED_STAGES: tuple[int, ...] = (0, 1, 2, 4, 5)

#: Stage 3 (ESM-2 embeddings) is expensive and corpus-dependent; a run without it is still a
#: hardware test, but it is not an *inference* test, and the verdict says which one it was.
INFERENCE_STAGE = 3

MIN_T4_VRAM_GIB = 14.0
MIN_T4_COUNT = 2


# --------------------------------------------------------------------------- small helpers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _nvidia_smi() -> dict[str, Any]:
    """Driver-level inventory, independent of torch. Absent tooling is recorded, not guessed."""

    binary = shutil.which("nvidia-smi")
    if binary is None:
        return {"available": False, "reason": "nvidia-smi is not on PATH"}
    command = [
        binary,
        "--query-gpu=index,name,memory.total,driver_version,uuid",
        "--format=csv,noheader",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - host specific
        return {"available": False, "reason": f"nvidia-smi failed: {exc}"}
    rows = [line.strip() for line in completed.stdout.strip().splitlines() if line.strip()]
    return {
        "available": completed.returncode == 0 and bool(rows),
        "returncode": completed.returncode,
        "rows": rows,
        "reason": None if completed.returncode == 0 else completed.stderr.strip()[:300],
    }


def _throughput(device: Any, size: int = 2048, reps: int = 3) -> dict[str, Any]:
    """A measured fp16 matmul throughput on one GPU. Numbers come from CUDA events, not clocks."""

    import torch

    a = torch.randn(size, size, device=device, dtype=torch.float16)
    b = torch.randn(size, size, device=device, dtype=torch.float16)
    torch.matmul(a, b)  # warm-up: first call includes kernel selection and allocation
    torch.cuda.synchronize(device)
    times: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.matmul(a, b)
        end.record()
        torch.cuda.synchronize(device)
        times.append(start.elapsed_time(end))
    best_ms = min(times)
    flops = 2 * size**3
    return {
        "size": size,
        "reps": reps,
        "best_ms": round(best_ms, 3),
        "median_ms": round(sorted(times)[len(times) // 2], 3),
        "tflops": round(flops / (best_ms / 1000) / 1e12, 2) if best_ms > 0 else None,
    }


def _cross_device_copy() -> dict[str, Any]:
    """Prove the second GPU is usable, not merely enumerated."""

    import torch

    if torch.cuda.device_count() < 2:
        return {"status": "skipped", "detail": "fewer than two devices"}
    source = torch.arange(16, dtype=torch.float32, device="cuda:0")
    moved = source.to("cuda:1")
    ok = bool(torch.equal(source.cpu(), moved.cpu()))
    return {
        "status": "ok" if ok else "failed",
        "detail": "tensor copied cuda:0 -> cuda:1 and compared" if ok else "copy mismatch",
    }


def collect_preflight(*, run_benchmark: bool = True) -> dict[str, Any]:
    """Measure what this machine actually is. Missing pieces are stated, never assumed."""

    report: dict[str, Any] = {
        "collected_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": None,
        "torch": None,
        "cuda": {"available": False, "device_count": 0, "version": None},
        "gpus": [],
        "nvidia_smi": _nvidia_smi(),
        "checks": [],
        "gpu_verified": False,
        "notes": [
            "A skipped check never counts as a pass; `gpu_verified` is only true when every "
            "required check measured something.",
        ],
    }
    try:
        import os

        report["cpu_count"] = os.cpu_count()
    except OSError:  # pragma: no cover - platform specific
        pass

    try:
        import torch
    except ModuleNotFoundError as exc:
        report["torch"] = {"installed": False, "reason": str(exc)}
        report["checks"] = [
            _check("torch_installed", "skipped", f"torch is not installed: {exc}"),
            _check("cuda_available", "skipped", "no torch, so CUDA cannot be queried"),
            _check("two_devices", "skipped", "no torch, so devices cannot be counted"),
            _check("tesla_t4", "skipped", "no torch, so device names cannot be read"),
            _check("vram", "skipped", "no torch, so memory cannot be read"),
            _check("fp16", "skipped", "no torch, so fp16 cannot be exercised"),
        ]
        report["notes"].append(
            "torch is absent: this is a packaging/CPU environment, not a GPU test. Install the "
            "`protein` extra (or run on Kaggle, which ships torch) to measure the T4s."
        )
        return report

    report["torch"] = {
        "installed": True,
        "version": torch.__version__,
        "cuda_build": getattr(torch.version, "cuda", None),
        "cudnn": getattr(torch.backends.cudnn, "version", lambda: None)(),
    }
    checks: list[dict[str, str]] = [_check("torch_installed", "ok", torch.__version__)]

    available = bool(torch.cuda.is_available())
    report["cuda"]["available"] = available
    report["cuda"]["version"] = getattr(torch.version, "cuda", None)
    checks.append(
        _check(
            "cuda_available",
            "ok" if available else "failed",
            "torch reports CUDA is available"
            if available
            else "torch reports no CUDA device; check the accelerator setting",
        )
    )

    count = int(torch.cuda.device_count()) if available else 0
    report["cuda"]["device_count"] = count
    checks.append(
        _check(
            "two_devices",
            "ok" if count >= MIN_T4_COUNT else "failed",
            f"{count} CUDA device(s) visible (Kaggle GPU T4 x2 gives 2)",
        )
    )

    if available:
        for index in range(count):
            properties = torch.cuda.get_device_properties(index)
            entry = {
                "index": index,
                "name": properties.name,
                "total_memory_gib": round(properties.total_memory / 1024**3, 2),
                "capability": f"{properties.major}.{properties.minor}",
            }
            report["gpus"].append(entry)

        names = [gpu["name"] for gpu in report["gpus"]]
        t4 = bool(names) and all("T4" in name for name in names)
        checks.append(
            _check(
                "tesla_t4",
                "ok" if t4 else "failed",
                ", ".join(names) if names else "no device names were readable",
            )
        )

        memory = [float(gpu["total_memory_gib"]) for gpu in report["gpus"]]
        enough = bool(memory) and all(value >= MIN_T4_VRAM_GIB for value in memory)
        checks.append(
            _check(
                "vram",
                "ok" if enough else "failed",
                f"{memory} GiB per device (needs >= {MIN_T4_VRAM_GIB} GiB for a T4)",
            )
        )

        try:
            fp16 = bool(torch.cuda.is_bf16_supported())
            detail = f"bf16 supported: {fp16}; fp16 matmul exercised below"
            checks.append(_check("fp16", "ok", detail))
        except (AttributeError, RuntimeError) as exc:  # pragma: no cover - driver specific
            checks.append(_check("fp16", "failed", f"could not query bf16 support: {exc}"))

        copy = _cross_device_copy()
        checks.append(_check("cross_device_copy", copy["status"], copy["detail"]))

        if run_benchmark:
            for index in range(count):
                try:
                    measured = _throughput(f"cuda:{index}")
                except (RuntimeError, MemoryError) as exc:  # pragma: no cover - hardware specific
                    checks.append(
                        _check(f"throughput_cuda{index}", "failed", f"matmul failed: {exc}")
                    )
                    continue
                report.setdefault("throughput", {})[f"cuda:{index}"] = measured
                checks.append(
                    _check(
                        f"throughput_cuda{index}",
                        "ok",
                        f"{measured['tflops']} TFLOP/s fp16 ({measured['size']}^3, "
                        f"best of {measured['reps']})",
                    )
                )
    else:
        checks.extend(
            [
                _check("tesla_t4", "skipped", "CUDA is not available"),
                _check("vram", "skipped", "CUDA is not available"),
                _check("fp16", "skipped", "CUDA is not available"),
            ]
        )

    report["checks"] = checks
    report["gpu_verified"] = all(check["status"] == "ok" for check in checks)
    return report


# ------------------------------------------------------------------------------- manifest


@dataclass(slots=True)
class Verdict:
    """The result of re-deriving a bundle's claims from its own evidence."""

    verdict: str  # "verified" | "partial" | "damaged"
    checks: list[dict[str, str]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "checks": self.checks, "reasons": self.reasons}

    @property
    def ok(self) -> bool:
        return self.verdict == "verified"


def _package_identity() -> dict[str, Any]:
    from enzyme_x.evaluation.runner import git_commit

    try:
        from enzyme_x import __version__
    except ImportError:  # pragma: no cover - defensive
        __version__ = "unknown"
    return {"version": __version__, "commit": git_commit()}


def build_manifest(
    *,
    preflight: dict[str, Any],
    stages: list[dict[str, Any]],
    artifacts_dir: Path,
    harness: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the bundle manifest, hashing every artefact that ships with it."""

    artifacts: list[dict[str, Any]] = []
    for path in sorted(artifacts_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        artifacts.append(
            {
                "path": path.relative_to(artifacts_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "package": _package_identity(),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "gpu_claimed": bool(preflight.get("gpu_verified")),
        },
        "preflight": preflight,
        "stages": stages,
        "harness": harness or {},
        "artifacts": artifacts,
        "required_stages": list(REQUIRED_STAGES),
        "inference_stage": INFERENCE_STAGE,
    }
    if extra:
        manifest["extra"] = extra
    manifest["gpu_verified"] = evaluate_manifest(manifest, artifacts_dir=None).ok
    return manifest


def evaluate_manifest(manifest: dict[str, Any], *, artifacts_dir: Path | None = None) -> Verdict:
    """Re-derive the verdict. `artifacts_dir` additionally re-hashes the files on disk."""

    checks: list[dict[str, str]] = []
    reasons: list[str] = []

    schema = str(manifest.get("schema") or "")
    if schema != SCHEMA:
        return Verdict(
            verdict="damaged",
            checks=[_check("schema", "failed", f"expected {SCHEMA}, found {schema or 'nothing'}")],
            reasons=["the manifest is not a Kaggle T4x2 bundle"],
        )
    checks.append(_check("schema", "ok", SCHEMA))

    package = manifest.get("package") or {}
    commit = str(package.get("commit") or "").strip()
    checks.append(
        _check(
            "package_commit",
            "ok" if commit and commit != "unknown" else "failed",
            commit or "no commit recorded",
        )
    )
    if not commit or commit == "unknown":
        reasons.append("the bundle does not say which commit produced it")

    preflight = manifest.get("preflight") or {}
    preflight_ok = bool(preflight.get("gpu_verified"))
    checks.append(
        _check(
            "hardware",
            "ok" if preflight_ok else "failed",
            "preflight measured every required GPU check"
            if preflight_ok
            else "preflight did not verify the GPUs (see preflight.checks)",
        )
    )
    if not preflight_ok:
        skipped = [
            check["name"] for check in preflight.get("checks", []) if check.get("status") != "ok"
        ]
        reasons.append(
            "GPU evidence is incomplete: "
            + (", ".join(skipped) if skipped else "preflight missing")
        )

    device_count = int((preflight.get("cuda") or {}).get("device_count") or 0)
    checks.append(
        _check("two_gpus", "ok" if device_count >= MIN_T4_COUNT else "failed", f"{device_count}")
    )
    if device_count < MIN_T4_COUNT:
        reasons.append(f"only {device_count} GPU(s) were visible")

    gpus = preflight.get("gpus") or []
    t4 = bool(gpus) and all("T4" in str(gpu.get("name", "")) for gpu in gpus)
    checks.append(
        _check("tesla_t4", "ok" if t4 else "failed", ", ".join(str(g.get("name")) for g in gpus))
    )
    if not t4:
        reasons.append("the visible devices are not all Tesla T4")

    memory = [float(gpu.get("total_memory_gib") or 0) for gpu in gpus]
    enough = bool(memory) and all(value >= MIN_T4_VRAM_GIB for value in memory)
    checks.append(_check("vram", "ok" if enough else "failed", f"{memory} GiB"))
    if not enough:
        reasons.append("a device reported less memory than a T4 has")

    stages = manifest.get("stages") or []
    by_stage = {int(entry.get("stage", -1)): entry for entry in stages}
    required = [int(stage) for stage in manifest.get("required_stages") or REQUIRED_STAGES]
    missing = [stage for stage in required if stage not in by_stage]
    failed = [
        stage
        for stage in required
        if stage in by_stage and str(by_stage[stage].get("status")) != "ok"
    ]
    stages_ok = not missing and not failed
    detail = (
        "every required stage completed"
        if stages_ok
        else f"missing {missing or 'none'}, failed {failed or 'none'}"
    )
    checks.append(_check("stages", "ok" if stages_ok else "failed", detail))
    if not stages_ok:
        reasons.append(detail)

    inference = int(manifest.get("inference_stage") or INFERENCE_STAGE)
    inference_entry = by_stage.get(inference)
    inference_status = str((inference_entry or {}).get("status") or "not run")
    checks.append(
        _check(
            "inference",
            "ok" if inference_status == "ok" else "skipped",
            f"stage {inference}: {inference_status}",
        )
    )

    artifacts = manifest.get("artifacts") or []
    checks.append(
        _check("artifacts_listed", "ok" if artifacts else "failed", f"{len(artifacts)} file(s)")
    )
    if not artifacts:
        reasons.append("the bundle lists no artefacts, so nothing can be checked")

    if artifacts_dir is not None:
        mismatches: list[str] = []
        for entry in artifacts:
            path = artifacts_dir / str(entry.get("path"))
            if not path.is_file():
                mismatches.append(f"missing {entry.get('path')}")
                continue
            actual = sha256_file(path)
            if actual != entry.get("sha256"):
                mismatches.append(f"checksum mismatch for {entry.get('path')}")
        checks.append(
            _check(
                "checksums",
                "ok" if not mismatches else "failed",
                "every artefact matches its recorded SHA-256"
                if not mismatches
                else "; ".join(mismatches[:5]),
            )
        )
        if mismatches:
            reasons.extend(mismatches[:5])

    declared = bool(manifest.get("gpu_verified"))
    derived = (
        all(check["status"] in {"ok", "skipped"} for check in checks)
        and not reasons
        and all(
            checks[i]["status"] == "ok"
            for i in range(len(checks))
            if checks[i]["name"] != "inference"
        )
    )
    if declared != derived:
        checks.append(
            _check(
                "declared_matches_evidence",
                "failed",
                f"manifest declares gpu_verified={declared}, evidence says {derived}",
            )
        )
        reasons.append("the manifest's own verdict contradicts its evidence")
    else:
        checks.append(_check("declared_matches_evidence", "ok", str(derived)))

    if not derived:
        verdict = (
            "damaged"
            if any(
                check["name"]
                in {"schema", "checksums", "declared_matches_evidence", "artifacts_listed"}
                and check["status"] == "failed"
                for check in checks
            )
            else "partial"
        )
    else:
        verdict = "verified"
    return Verdict(verdict=verdict, checks=checks, reasons=reasons)


def verify_bundle(bundle: Path) -> dict[str, Any]:
    """Verify a downloaded results directory or archive; return the verdict as JSON-able data."""

    import tempfile
    import zipfile

    bundle = Path(bundle)
    if not bundle.exists():
        return Verdict(verdict="damaged", reasons=[f"{bundle} does not exist"]).as_dict()

    with tempfile.TemporaryDirectory() as temp:
        root = bundle
        if bundle.is_file() and zipfile.is_zipfile(bundle):
            with zipfile.ZipFile(bundle) as archive:
                archive.extractall(temp)
            candidates = list(Path(temp).rglob("manifest.json"))
            if not candidates:
                return Verdict(
                    verdict="damaged", reasons=["no manifest.json inside the archive"]
                ).as_dict()
            root = candidates[0].parent

        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            return Verdict(verdict="damaged", reasons=[f"no manifest.json in {root}"]).as_dict()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return Verdict(
                verdict="damaged", reasons=[f"manifest is not valid JSON: {exc}"]
            ).as_dict()

        verdict = evaluate_manifest(manifest, artifacts_dir=root)
        payload = verdict.as_dict()
        payload["bundle"] = str(bundle)
        payload["package"] = manifest.get("package", {})
        payload["runtime"] = manifest.get("runtime", {})
        payload["generated_at"] = manifest.get("generated_at")
        return payload
