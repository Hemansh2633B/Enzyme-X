"""ESMFold2 / ESMFold2-Fast adapter (Biohub ``esm`` package).

Verified upstream API (Biohub/esm README, 2026-12-27)::

    from esm.models.esmfold2 import (
        EsmFold2Model, ESMFold2InputBuilder,
        ProteinInput, StructurePredictionInput,
    )
    model = EsmFold2Model.from_pretrained("biohub/ESMFold2.1", device="cuda").eval()
    spi = StructurePredictionInput(sequences=[ProteinInput(id="A", sequence=SEQ)])
    result = ESMFold2InputBuilder().fold(model, spi, num_loops=20,
                                         num_sampling_steps=100, seed=0)
    result.complex.to_mmcif(), result.plddt, result.ptm, result.iptm

Two checkpoints are gated here:

- ``biohub/ESMFold2`` — MSA-conditioned (full), for hard targets.
- ``biohub/ESMFold2-Fast`` — single-sequence, throughput variant
  (``esmfold2-fast-2026-05`` hosted string; local repo above).

Both are ~26 GB downloads embedding an ESMC-6B trunk, MIT-licensed
(code + weights). Nothing is downloaded at import or construction time;
the first ``load()`` performs the upstream ``from_pretrained`` call.
Legacy ESMFold v1 (``esmfold`` pip package) is *not* integrated — it is
superseded by ESMFold2 and remains carded evaluate-only.
"""

from __future__ import annotations

import importlib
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

ESMFOLD2_VARIANTS: dict[str, dict[str, Any]] = {
    "esmfold2": {
        "checkpoint_id": "biohub/ESMFold2",
        "supports_msa": True,
        "parameters": "ESMC-6B trunk",
    },
    "esmfold2-fast": {
        "checkpoint_id": "biohub/ESMFold2-Fast",
        "supports_msa": False,
        "parameters": "ESMC-6B trunk",
    },
}

_INSTALL_HINT = (
    "ESMFold2 requires the Biohub `esm` package (`pip install 'esm>=3'`) and "
    "a CUDA GPU for practical use (CPU possible but slow, ~25 GB RAM). The "
    "checkpoint (~26 GB) downloads on first load from Hugging Face. See "
    "docs/models/MODEL_INSTALLATION.md. Enzyme-X core dependencies are "
    "unaffected."
)


class ESMFold2Adapter(StructurePredictionAdapter):
    """Gated in-process ESMFold2 adapter (no shells, no fabricated output)."""

    def __init__(
        self,
        variant: str = "esmfold2-fast",
        *,
        device: str = "cuda",
        model_id: str | None = None,
        revision: str | None = None,
    ) -> None:
        if variant not in ESMFOLD2_VARIANTS:
            raise ValueError(
                f"unknown ESMFold2 variant {variant!r}; choose from {sorted(ESMFOLD2_VARIANTS)}"
            )
        self.variant = variant
        self.model_key = variant
        self.spec = ESMFOLD2_VARIANTS[variant]
        self.device = device
        self.model_id = model_id or str(self.spec["checkpoint_id"])
        self.revision = revision
        self._model: Any = None
        self._builder_cls: Any = None
        self._classes: dict[str, Any] = {}

    def load(self) -> dict[str, Any]:
        if self._model is not None:
            return self.model_info()
        try:
            module = importlib.import_module("esm.models.esmfold2")
        except ImportError as exc:
            raise ModelNotInstalledError(f"ESMFold2 unavailable: {exc}. {_INSTALL_HINT}") from exc
        model_cls = getattr(module, "EsmFold2Model", None) or getattr(module, "ESMFold2Model", None)
        builder_cls = getattr(module, "ESMFold2InputBuilder", None) or getattr(
            module, "EsmFold2InputBuilder", None
        )
        if model_cls is None or builder_cls is None:
            raise ModelInferenceError(
                "installed `esm` package exposes no EsmFold2Model/ESMFold2InputBuilder; "
                "the installed version is not the Biohub/esm ESMFold2 API."
            )
        kwargs: dict[str, Any] = {}
        if self.device:
            kwargs["device"] = self.device
        if self.revision:
            kwargs["revision"] = self.revision
        try:
            model = model_cls.from_pretrained(self.model_id, **kwargs)
        except TypeError:
            model = model_cls.from_pretrained(self.model_id)
        if hasattr(model, "eval"):
            model = model.eval()
        if self.device and self.device != "cpu" and hasattr(model, "to"):
            try:
                model = model.to(self.device)
            except Exception:  # noqa: BLE001 - from_pretrained(device=) already placed it
                pass
        self._model = model
        self._builder_cls = builder_cls
        self._classes = {
            "ProteinInput": getattr(module, "ProteinInput", None),
            "DNAInput": getattr(module, "DNAInput", None),
            "RNAInput": getattr(module, "RNAInput", None),
            "LigandInput": getattr(module, "LigandInput", None),
            "StructurePredictionInput": getattr(module, "StructurePredictionInput", None),
        }
        return self.model_info()

    def model_info(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "model_id": self.model_id,
            "model_revision": self.revision,
            "supports_msa": bool(self.spec["supports_msa"]),
            "device": self.device,
        }

    def predict(
        self, request: StructurePredictionRequest, **kwargs: Any
    ) -> StructurePredictionResult:
        if kwargs:
            raise DataValidationError(
                f"{self.variant} adapter received unsupported options: {sorted(kwargs)}"
            )
        self.load()
        if request.msa_path and not self.spec["supports_msa"]:
            raise DataValidationError(
                f"{self.variant} is single-sequence only and does not accept an MSA; "
                "use the esmfold2 (MSA-conditioned) variant or run without MSA."
            )
        classes = self._classes
        ProteinInput = classes.get("ProteinInput")
        StructurePredictionInput = classes.get("StructurePredictionInput")
        if ProteinInput is None or StructurePredictionInput is None:
            raise ModelInferenceError("ESMFold2 input classes missing from installed esm package")
        sequences: list[Any] = []
        for entry in request.sequences:
            kind = str(entry.get("kind", "protein")).lower()
            seq_id = str(entry.get("id", "A"))
            if kind == "protein":
                sequences.append(ProteinInput(id=seq_id, sequence=str(entry["sequence"])))
            elif kind in {"dna", "rna"}:
                cls = classes.get("DNAInput" if kind == "dna" else "RNAInput")
                if cls is None:
                    raise ModelInferenceError(f"installed esm package has no {kind.upper()}Input")
                sequences.append(cls(id=seq_id, sequence=str(entry["sequence"])))
            elif kind == "ligand":
                cls = classes.get("LigandInput")
                if cls is None:
                    raise ModelInferenceError("installed esm package has no LigandInput")
                if entry.get("ccd") is not None:
                    sequences.append(cls(id=seq_id, ccd=list(entry["ccd"])))
                elif entry.get("smiles") is not None:
                    sequences.append(cls(id=seq_id, smiles=str(entry["smiles"])))
                else:
                    raise DataValidationError("ligand entry needs 'ccd' codes or 'smiles'")
            else:
                raise DataValidationError(f"unsupported ESMFold2 entity kind {kind!r}")
        spi = StructurePredictionInput(sequences=sequences)
        builder = self._builder_cls()
        fold_kwargs: dict[str, Any] = {
            "num_loops": request.num_loops,
            "num_sampling_steps": request.num_sampling_steps,
            "num_diffusion_samples": request.num_diffusion_samples,
        }
        if request.seeds:
            fold_kwargs["seed"] = int(request.seeds[0])
        if request.msa_path:
            fold_kwargs["msa_path"] = request.msa_path
        try:
            result = builder.fold(self._model, spi, **fold_kwargs)
        except TypeError:
            # Older/alternate signatures may not accept msa_path; retry without it
            # only when no MSA was requested (never silently drop an MSA).
            if request.msa_path:
                raise
            fold_kwargs.pop("msa_path", None)
            result = builder.fold(self._model, spi, **fold_kwargs)
        complex_obj = getattr(result, "complex", None)
        if complex_obj is None or not hasattr(complex_obj, "to_mmcif"):
            raise ModelInferenceError("ESMFold2 result exposes no complex.to_mmcif()")
        plddt_raw = getattr(result, "plddt", None)
        plddt: list[float] | None = None
        if plddt_raw is not None:
            try:
                plddt = [float(v) for v in plddt_raw.detach().cpu().tolist()]
            except Exception:  # noqa: BLE001 - numpy/list fallbacks
                try:
                    plddt = [float(v) for v in list(plddt_raw)]
                except TypeError:
                    plddt = None
        return StructurePredictionResult(
            coordinates=str(complex_obj.to_mmcif()),
            format="mmcif",
            model_key=self.model_key,
            model_id=self.model_id,
            model_revision=self.revision,
            plddt=plddt,
            ptm=float(result.ptm) if getattr(result, "ptm", None) is not None else None,
            iptm=float(result.iptm) if getattr(result, "iptm", None) is not None else None,
            confidence={
                "ptm": float(result.ptm) if getattr(result, "ptm", None) is not None else None,
                "iptm": float(result.iptm) if getattr(result, "iptm", None) is not None else None,
                "plddt_mean": (sum(plddt) / len(plddt)) if plddt else None,
                "plddt_kind": "plddt",
            },
            provenance={
                "engine": "esmfold2",
                "variant": self.variant,
                "num_loops": request.num_loops,
                "num_sampling_steps": request.num_sampling_steps,
                "num_diffusion_samples": request.num_diffusion_samples,
                "seeds": list(request.seeds),
                "device": self.device,
            },
        )

    def close(self) -> None:
        self._model = None
