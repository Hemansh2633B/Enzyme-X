"""AlphaFold 3 (official) adapter — external checkout only, never bundled.

Licence/access facts (verified 2026-12-27 against the upstream repo):

- Source code: Apache-2.0.
- Model parameters: request-gated under the *AlphaFold 3 Model Parameters
  Terms of Use* (``WEIGHTS_TERMS_OF_USE.md`` in the official repo). They
  are **not** redistributable and are never downloaded, bundled or cached
  by Enzyme-X. Self-hosted parameter use is for non-commercial research;
  Google Cloud offers a commercial route, which is out of scope here.
- Runtime requirements (upstream): Linux, NVIDIA GPU (compute capability
  ≥ 8.0), up to ~1 TB of genetic databases, ≥64 GB RAM recommended.

This adapter therefore only *drives a user-supplied official checkout*
(``run_alphafold.py``) with a fixed argv (no shell), writes the documented
AF3 JSON input, and parses the documented outputs (``*_model.cif``,
``*_ranking_scores.csv``, ``*_summary_confidences.json`` /
``*_confidences.json``). OpenFold3 remains the open reproduction path and
is the default in Enzyme-X; this adapter exists for operators who already
hold legitimate parameter access in an isolated environment.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import (
    DataValidationError,
    ModelInferenceError,
    ModelNotInstalledError,
)
from enzyme_x.model_zoo.structure.base import (
    StructurePredictionAdapter,
    StructurePredictionRequest,
    StructurePredictionResult,
)

_INSTALL_HINT = (
    "AlphaFold 3 is not bundled with Enzyme-X. To enable it: (1) clone the "
    "official repo (https://github.com/google-deepmind/alphafold3, Apache-2.0 "
    "code), (2) request the model parameters under the AlphaFold 3 Model "
    "Parameters Terms of Use, (3) provision the genetic databases and a "
    "CC>=8.0 NVIDIA GPU in an isolated environment, (4) point "
    "ENZYME_X_ALPHAFOLD3_PATH at the checkout (or its run_alphafold.py). "
    "See docs/models/MODEL_INSTALLATION.md."
)


def resolve_af3_runner(path: str | Path | None) -> Path:
    """Resolve ``run_alphafold.py`` from a checkout dir or script path."""
    if not path:
        raise ModelNotInstalledError(f"AlphaFold 3 runner not configured. {_INSTALL_HINT}")
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate
    script = candidate / "run_alphafold.py"
    if script.is_file():
        return script
    raise ModelNotInstalledError(
        f"AlphaFold 3 checkout not found at {candidate} (expected run_alphafold.py). "
        f"{_INSTALL_HINT}"
    )


def build_af3_input(request: StructurePredictionRequest, *, name: str) -> dict[str, Any]:
    """Build the documented AlphaFold 3 JSON input payload."""
    entities: list[dict[str, Any]] = []
    for entry in request.sequences:
        kind = str(entry.get("kind", "protein")).lower()
        seq_id = str(entry.get("id", "A"))
        if kind == "protein":
            protein: dict[str, Any] = {"id": seq_id, "sequence": str(entry["sequence"])}
            if entry.get("unpaired_msa") is not None:
                protein["unpairedMsa"] = entry["unpaired_msa"]
            if entry.get("paired_msa") is not None:
                protein["pairedMsa"] = entry["paired_msa"]
            if entry.get("templates") is not None:
                protein["templates"] = entry["templates"]
            entities.append({"protein": protein})
        elif kind in {"dna", "rna"}:
            entities.append({kind: {"id": seq_id, "sequence": str(entry["sequence"])}})
        elif kind == "ligand":
            ligand: dict[str, Any] = {"id": seq_id}
            if entry.get("ccd") is not None:
                ligand["ccdCodes"] = list(entry["ccd"])
            elif entry.get("smiles") is not None:
                ligand["smiles"] = str(entry["smiles"])
            else:
                raise DataValidationError("ligand entry needs 'ccdCodes' or 'smiles'")
            entities.append({"ligand": ligand})
        else:
            raise DataValidationError(f"unsupported AlphaFold 3 entity kind {kind!r}")
    payload: dict[str, Any] = {
        "name": name,
        "modelSeeds": [int(s) for s in request.seeds] or [1],
        "sequences": entities,
    }
    payload.update(request.options.get("af3_extra", {}))
    return payload


def parse_af3_outputs(out_dir: Path) -> dict[str, Any]:
    """Extract coordinates + confidence summary from AF3 output files."""
    cifs = sorted(out_dir.rglob("*_model.cif")) or sorted(out_dir.rglob("*.cif"))
    if not cifs:
        raise ModelInferenceError(f"AlphaFold 3 produced no .cif in {out_dir}")
    best = cifs[0]
    confidence: dict[str, Any] = {}
    for json_path in sorted(out_dir.rglob("*summary_confidences.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            confidence.update(data)
            break
    for csv_path in sorted(out_dir.rglob("*ranking_scores.csv")):
        try:
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except OSError:
            continue
        if rows:
            confidence.setdefault("ranking_scores", rows)
            for key in ("ranking_score", "iptm", "ptm", "fraction_disordered", "has_clash"):
                if key in rows[0]:
                    try:
                        confidence[key] = float(rows[0][key])
                    except (TypeError, ValueError):
                        confidence[key] = rows[0][key]
        break
    return {
        "coordinates": best.read_text(encoding="utf-8"),
        "format": "mmcif",
        "structure_file": best,
        "confidence": confidence,
    }


class AlphaFold3Adapter(StructurePredictionAdapter):
    """Drive a user-supplied official AlphaFold 3 checkout (subprocess)."""

    def __init__(
        self,
        *,
        checkout_path: str | Path | None = None,
        model_dir: str | Path | None = None,
        db_dir: str | Path | None = None,
        python_executable: str | None = None,
        timeout_seconds: float = 3600.0,
    ) -> None:
        self.model_key = "alphafold3"
        self.checkout_path = checkout_path
        self.model_dir = model_dir
        self.db_dir = db_dir
        self.python_executable = python_executable
        self.timeout_seconds = timeout_seconds
        self._runner: Path | None = None

    def load(self) -> dict[str, Any]:
        self._runner = resolve_af3_runner(self.checkout_path)
        if not self.model_dir or not Path(self.model_dir).exists():
            raise ModelNotInstalledError(
                "AlphaFold 3 model-parameters directory not found "
                f"(model_dir={self.model_dir!r}). Parameters are request-gated under "
                f"the AlphaFold 3 Model Parameters Terms of Use. {_INSTALL_HINT}"
            )
        return self.model_info()

    def model_info(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "runner": str(self._runner) if self._runner else None,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "licence_weights": "AlphaFold 3 Model Parameters Terms of Use (request-gated)",
        }

    def predict(
        self, request: StructurePredictionRequest, **kwargs: Any
    ) -> StructurePredictionResult:
        work_dir = kwargs.pop("work_dir", None)
        if work_dir is None:
            raise DataValidationError(
                "AlphaFold3Adapter.predict requires a work_dir keyword argument"
            )
        name = str(kwargs.pop("name", "enzyme_x_prediction"))
        extra_argv = kwargs.pop("extra_argv", None)
        if kwargs:
            raise DataValidationError(
                f"AlphaFold3Adapter received unsupported options: {sorted(kwargs)}"
            )
        self.load()
        assert self._runner is not None
        work_dir = Path(work_dir)
        input_dir = work_dir / "input"
        output_dir = work_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = build_af3_input(request, name=name)
        input_path = input_dir / f"{name}.json"
        input_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        argv: list[str] = [
            self.python_executable or sys.executable,
            str(self._runner),
            f"--input_dir={input_dir}",
            f"--output_dir={output_dir}",
            f"--model_dir={self.model_dir}",
        ]
        if self.db_dir:
            argv.append(f"--db_dir={self.db_dir}")
        argv.extend(extra_argv or [])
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
                f"AlphaFold 3 timed out after {self.timeout_seconds} seconds"
            ) from exc
        except OSError as exc:
            raise ModelInferenceError(f"failed to launch AlphaFold 3: {exc}") from exc
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "")[-2000:]
            raise ModelInferenceError(
                f"AlphaFold 3 failed (exit {completed.returncode}): {tail[-500:]}"
            )
        parsed = parse_af3_outputs(output_dir)
        confidence = parsed["confidence"]
        return StructurePredictionResult(
            coordinates=str(parsed["coordinates"]),
            format="mmcif",
            model_key=self.model_key,
            model_id="alphafold3",
            confidence={
                "ranking_score": confidence.get("ranking_score"),
                "iptm": confidence.get("iptm"),
                "ptm": confidence.get("ptm"),
                "fraction_disordered": confidence.get("fraction_disordered"),
                "has_clash": confidence.get("has_clash"),
                "raw_summary": confidence,
            },
            provenance={
                "engine": "alphafold3",
                "runner": str(self._runner),
                "input_name": name,
                "seeds": list(request.seeds),
                "note": "weights used under AF3 Model Parameters Terms of Use (operator-supplied)",
            },
        )
