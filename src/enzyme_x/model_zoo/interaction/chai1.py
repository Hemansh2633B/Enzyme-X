"""Chai-1 interaction/structure adapter (``chai_lab``, Apache-2.0).

Verified upstream facts (chaidiscovery/chai-lab README, 2026-12-27):
``pip install chai_lab==0.6.1``; Linux + Python ≥3.10 + CUDA/bf16 GPU;
CLI ``chai-lab fold input.fasta output_folder`` (five samples by default,
``--use-msa-server``/``--msa-server-url`` options); Python entry point
``chai_lab.chai1.run_inference``; weights auto-download under the package
``downloads`` dir unless ``CHAI_DOWNLOADS_DIR`` is set.

Integration choice: like Boltz-2, Enzyme-X drives Chai-1 through its
documented CLI with a fixed argv (no shell), which isolates the heavy
environment and keeps failures attributable. Outputs (predicted complex
CIFs + aggregate scores) are computational hypotheses — never measured
binding, never PET-degradation evidence.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import (
    DataValidationError,
    ModelInferenceError,
    ModelNotInstalledError,
)
from enzyme_x.model_zoo.structure.base import (
    StructurePredictionRequest,
    StructurePredictionResult,
)

_INSTALL_HINT = (
    "Chai-1 requires the optional `chai_lab` package on a CUDA/bf16 GPU "
    "machine: `pip install chai_lab==0.6.1` in an isolated environment "
    "(see docs/models/MODEL_INSTALLATION.md). Weights download on first "
    "use into the package downloads dir (or $CHAI_DOWNLOADS_DIR)."
)


def locate_chai_lab(executable: str | None = None) -> Path:
    """Resolve the ``chai-lab`` executable or raise actionable guidance."""
    for candidate in (executable, "chai-lab", "chai_lab"):
        if not candidate:
            continue
        resolved = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if resolved:
            return Path(resolved)
    if importlib.util.find_spec("chai_lab") is not None:
        raise ModelNotInstalledError(
            "chai_lab is installed but its `chai-lab` console script is not on "
            f"PATH. {_INSTALL_HINT}"
        )
    raise ModelNotInstalledError(f"Chai-1 unavailable (no chai-lab CLI). {_INSTALL_HINT}")


def build_chai_fasta(request: StructurePredictionRequest) -> str:
    """Render the request as the FASTA ``chai-lab fold`` consumes.

    Chai FASTA conventions: ``>protein|name=A`` headers, ``>ligand|name=L``
    followed by a SMILES line.
    """
    lines: list[str] = []
    for entry in request.sequences:
        kind = str(entry.get("kind", "protein")).lower()
        seq_id = str(entry.get("id", "A"))
        if kind == "protein":
            lines.append(f">protein|name={seq_id}")
            lines.append(str(entry["sequence"]))
        elif kind == "ligand":
            smiles = entry.get("smiles")
            if not smiles:
                raise DataValidationError(
                    "Chai-1 CLI ligand input requires SMILES (CCD codes need the Python API)"
                )
            lines.append(f">ligand|name={seq_id}")
            lines.append(str(smiles))
        elif kind in {"dna", "rna"}:
            lines.append(f">{kind}|name={seq_id}")
            lines.append(str(entry["sequence"]))
        else:
            raise DataValidationError(f"unsupported Chai-1 entity kind {kind!r}")
    return "\n".join(lines) + "\n"


def parse_chai_outputs(out_dir: Path) -> dict[str, Any]:
    """Extract the best predicted CIF + aggregate scores from Chai output.

    ``chai-lab fold`` writes ``pred.model_idx_<n>.cif`` files and an
    ``aggregates_scores.json``; selection is by file order (model_idx_0 is
    the top-ranked sample upstream) — we record *all* candidates in the
    provenance instead of pretending a re-ranking happened here.
    """
    cifs = sorted(out_dir.rglob("*.cif"))
    if not cifs:
        cifs = sorted(out_dir.rglob("*.pdb"))
    scores: dict[str, Any] = {}
    for candidate in sorted(out_dir.rglob("*scores*.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            scores = data
            break
    return {
        "structure_file": cifs[0] if cifs else None,
        "candidate_files": [str(c) for c in cifs],
        "scores": scores,
    }


class Chai1Adapter:
    """Gated Chai-1 adapter (CLI subprocess; typed request/result)."""

    model_key = "chai1"

    def __init__(
        self,
        *,
        executable: str | None = None,
        timeout_seconds: float = 3600.0,
        use_msa_server: bool = False,
        msa_server_url: str | None = None,
        num_trunk_recycles: int | None = None,
    ) -> None:
        self.executable = executable
        self.timeout_seconds = timeout_seconds
        self.use_msa_server = use_msa_server
        self.msa_server_url = msa_server_url
        self.num_trunk_recycles = num_trunk_recycles
        self._resolved: Path | None = None

    def load(self) -> dict[str, Any]:
        self._resolved = locate_chai_lab(self.executable)
        return self.model_info()

    def model_info(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "executable": str(self._resolved) if self._resolved else None,
            "chai_lab_importable": importlib.util.find_spec("chai_lab") is not None,
            "licence": "Apache-2.0 (code and weights, chaidiscovery/chai-lab)",
        }

    def predict(
        self,
        request: StructurePredictionRequest,
        *,
        work_dir: Path,
        output_name: str = "chai1_prediction",
    ) -> StructurePredictionResult:
        self.load()
        assert self._resolved is not None
        work_dir = Path(work_dir)
        out_dir = work_dir / "output"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = work_dir / f"{output_name}.fasta"
        fasta_path.write_text(build_chai_fasta(request), encoding="utf-8")
        argv = [str(self._resolved), "fold", str(fasta_path), str(out_dir)]
        if self.use_msa_server:
            argv.append("--use-msa-server")
        if self.msa_server_url:
            argv.extend(["--msa-server-url", self.msa_server_url])
        if self.num_trunk_recycles is not None:
            argv.extend(["--num-trunk-recycles", str(self.num_trunk_recycles)])
        try:
            completed = subprocess.run(
                argv,
                cwd=work_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ModelInferenceError(
                f"Chai-1 timed out after {self.timeout_seconds} seconds"
            ) from exc
        except OSError as exc:
            raise ModelInferenceError(f"failed to launch Chai-1: {exc}") from exc
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "")[-2000:]
            raise ModelInferenceError(f"Chai-1 failed (exit {completed.returncode}): {tail[-500:]}")
        parsed = parse_chai_outputs(out_dir)
        structure_file: Path | None = parsed["structure_file"]
        if structure_file is None:
            raise ModelInferenceError(f"Chai-1 produced no structure file in {out_dir}")
        scores = parsed["scores"] if isinstance(parsed["scores"], dict) else {}
        return StructurePredictionResult(
            coordinates=structure_file.read_text(encoding="utf-8"),
            format="mmcif" if structure_file.suffix == ".cif" else "pdb",
            model_key=self.model_key,
            model_id="chai1",
            confidence={"scores": scores},
            provenance={
                "engine": "chai1",
                "executable": str(self._resolved),
                "candidate_files": parsed["candidate_files"],
                "use_msa_server": self.use_msa_server,
                "note": "computational hypothesis; not a measured binding event",
            },
        )

    def close(self) -> None:
        return None
