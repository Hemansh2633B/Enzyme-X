"""NVIDIA BioNeMo provider layer (NIM containers / hosted BioNeMo API).

Design rules (Sprint 2/3 governance):

- **No bundled endpoints or credentials.** The base URL comes from
  ``ENZYME_X_BIONEMO_ENDPOINT`` (or an explicit constructor argument) and
  the API key is read *at call time* from the environment variable named
  by ``ENZYME_X_BIONEMO_API_KEY_ENV`` (default ``NGC_API_KEY``). Keys are
  never stored on the provider, never logged and never written to
  provenance; only the env-var *name* is recorded.
- **Provider, not replacement.** Native local adapters (ESM-2, ESMC, …)
  remain the primary path. This provider exists for deployments that run
  BioNeMo NIM containers (self-hosted, same REST contract) or the hosted
  BioNeMo API; outputs are labelled with the deployment identity so they
  can never be confused with local-checkpoint embeddings.
- **Deployment-configurable wire format.** NIM endpoint paths/response
  fields vary by model card and NVIDIA release; the defaults below
  (``POST /esm2/embeddings`` → ``{"embedding": [...]}``) match the
  documented hosted pattern and are overridable per deployment. Response
  parsing is defensive (pooled ``embedding`` or per-residue
  ``embeddings``) and fails loudly on unexpected shapes.
- The HTTP transport is injectable for hermetic tests; production uses
  ``httpx`` when available, else ``urllib``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import numpy as np

from enzyme_x.core.exceptions import (
    DataValidationError,
    ModelInferenceError,
    ModelNotInstalledError,
)
from enzyme_x.protein_intelligence.embeddings.base import (
    EmbeddingResult,
    ModelMetadata,
    ProteinEmbeddingModel,
)
from enzyme_x.protein_intelligence.embeddings.config import EmbeddingModelConfig

# Transport: (method, url, headers, json_payload, timeout) -> (status, parsed_json)
Transport = Callable[[str, str, dict[str, str], dict[str, Any] | None, float], tuple[int, Any]]

_DEFAULT_ENDPOINTS: dict[str, str] = {
    "bionemo-esm2": "/esm2/embeddings",
    "bionemo-esm1nv": "/protein_sequence_embedding",
}
_DEFAULT_MODELS: dict[str, str] = {
    "bionemo-esm2": "esm2 (BioNeMo NIM deployment)",
    "bionemo-esm1nv": "esm1nv (BioNeMo NIM deployment)",
}


def _require_http_scheme(url: str) -> None:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"BioNeMo endpoint must use http/https, got scheme {scheme!r}")


def _urllib_transport(
    method: str, url: str, headers: dict[str, str], payload: dict[str, Any] | None, timeout: float
) -> tuple[int, Any]:
    _require_http_scheme(url)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read().decode("utf-8")
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            parsed: Any = json.loads(body) if body else {}
        except json.JSONDecodeError:
            parsed = {"error": body[:500]}
        return exc.code, parsed


def _httpx_transport(
    method: str, url: str, headers: dict[str, str], payload: dict[str, Any] | None, timeout: float
) -> tuple[int, Any]:
    import httpx

    _require_http_scheme(url)
    with httpx.Client(timeout=timeout) as client:
        response = client.request(method, url, headers=headers, json=payload)
        try:
            parsed = response.json()
        except ValueError:
            parsed = {"error": response.text[:500]}
        return response.status_code, parsed


def default_transport() -> Transport:
    try:
        import httpx  # noqa: F401

        return _httpx_transport
    except ImportError:
        return _urllib_transport


class BioNeMoProvider(ProteinEmbeddingModel):
    """Protein-embedding provider backed by a BioNeMo NIM deployment."""

    def __init__(
        self,
        model_key: str = "bionemo-esm2",
        config: EmbeddingModelConfig | None = None,
        *,
        base_url: str | None = None,
        api_key_env: str | None = None,
        endpoint_path: str | None = None,
        timeout_seconds: float | None = None,
        transport: Transport | None = None,
    ) -> None:
        if model_key not in _DEFAULT_ENDPOINTS:
            raise ValueError(
                f"unknown BioNeMo provider model {model_key!r}; "
                f"choose from {sorted(_DEFAULT_ENDPOINTS)}"
            )
        self.model_key = model_key
        self.config = config or EmbeddingModelConfig(model_name=model_key, model_id=model_key)
        settings_url: str | None = None
        settings_env: str | None = None
        settings_timeout: float | None = None
        try:
            from enzyme_x.config import get_settings

            settings = get_settings()
            settings_url = settings.bionemo_endpoint
            settings_env = settings.bionemo_api_key_env
            settings_timeout = settings.bionemo_timeout_seconds
        except Exception:  # noqa: BLE001 - provider must stay constructible in tests
            pass
        resolved_url = base_url or settings_url
        if resolved_url:
            parsed = urlparse(resolved_url)
            if parsed.username or parsed.password:
                raise DataValidationError(
                    "BioNeMo endpoint URL must not embed credentials; "
                    "provide the key via the environment instead"
                )
        self.base_url = resolved_url.rstrip("/") if resolved_url else None
        self.api_key_env = api_key_env or settings_env or "NGC_API_KEY"
        self.endpoint_path = endpoint_path or _DEFAULT_ENDPOINTS[model_key]
        self.timeout_seconds = float(timeout_seconds or settings_timeout or 120.0)
        self._transport: Transport = transport or default_transport()
        self._configured = False

    # -- configuration -----------------------------------------------------

    def _require_configuration(self) -> str:
        """Validate env-based configuration; return the API key (call-local)."""
        if not self.base_url:
            raise ModelNotInstalledError(
                "BioNeMo endpoint not configured. Set ENZYME_X_BIONEMO_ENDPOINT "
                "to your NIM base URL (e.g. http://localhost:8000 for a local "
                "container, or the hosted BioNeMo API URL). No endpoint is "
                "bundled with Enzyme-X."
            )
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ModelNotInstalledError(
                f"BioNeMo API key not available: environment variable "
                f"{self.api_key_env} is unset. Export {self.api_key_env}=... in "
                "your shell/secret manager; Enzyme-X never stores keys."
            )
        return key

    def load(self) -> ModelMetadata:
        self._require_configuration()
        self._configured = True
        return self.model_metadata()

    def health(self) -> dict[str, Any]:
        """Probe the NIM readiness endpoint (no key required by most NIMs)."""
        if not self.base_url:
            return {"configured": False, "reason": "ENZYME_X_BIONEMO_ENDPOINT unset"}
        status, _ = self._transport(
            "GET", f"{self.base_url}/v1/health/ready", {}, None, self.timeout_seconds
        )
        return {"configured": True, "ready": status == 200, "status": status}

    # -- embedding ---------------------------------------------------------

    def _post(self, payload: dict[str, Any]) -> Any:
        key = self._require_configuration()
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}{self.endpoint_path}"
        try:
            status, parsed = self._transport("POST", url, headers, payload, self.timeout_seconds)
        except Exception as exc:  # noqa: BLE001 - transport errors become inference errors
            raise ModelInferenceError(f"BioNeMo request failed: {exc}") from exc
        if status >= 400:
            detail = ""
            if isinstance(parsed, dict):
                detail = str(parsed.get("detail") or parsed.get("error") or "")[:300]
            raise ModelInferenceError(f"BioNeMo endpoint returned HTTP {status} {detail}".strip())
        return parsed

    @staticmethod
    def _extract_vectors(parsed: Any, sequence_length: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Return (pooled_vector, residue_matrix|None) from a NIM response."""
        if not isinstance(parsed, dict):
            raise ModelInferenceError(f"BioNeMo returned non-object payload: {type(parsed)!r}")
        candidate: Any = parsed
        for key in ("result", "data"):
            if isinstance(candidate.get(key), dict):
                candidate = candidate[key]
                break
        if isinstance(candidate.get("embedding"), list):
            vector = np.asarray(candidate["embedding"], dtype=np.float32)
            if vector.ndim != 1:
                raise ModelInferenceError("BioNeMo 'embedding' is not a 1-D vector")
            return vector, None
        embeddings = candidate.get("embeddings") or candidate.get("per_residue_embedding")
        if isinstance(embeddings, list) and embeddings:
            matrix = np.asarray(embeddings, dtype=np.float32)
            if matrix.ndim == 3:
                matrix = matrix[0]
            if matrix.ndim != 2:
                raise ModelInferenceError("BioNeMo per-residue embeddings have unexpected shape")
            rows = matrix
            if rows.shape[0] == sequence_length + 2:
                rows = rows[1:-1]
            return rows.mean(axis=0).astype(np.float32), rows.astype(np.float32)
        raise ModelInferenceError(
            "BioNeMo response contains neither 'embedding' nor 'embeddings'; "
            f"keys={sorted(candidate)}"
        )

    def embed_sequence(self, sequence: str) -> EmbeddingResult:
        parsed = self._post({"sequence": sequence})
        vector, residues = self._extract_vectors(parsed, len(sequence))
        return EmbeddingResult(
            vector=vector,
            residue_embeddings=residues
            if (residues is not None and self.config.save_residue_embeddings)
            else None,
            window_boundaries=[(0, len(sequence))],
            is_chunked=False,
            pooling=self.config.pooling,
            layer_index=self.config.layer,
            dimension=int(vector.shape[0]),
        )

    def embed_batch(self, sequences: list[str]) -> list[EmbeddingResult]:
        # NIMs serve per-sequence requests; the batch engine isolates
        # per-record failures. Sequential calls preserve input order.
        return [self.embed_sequence(seq) for seq in sequences]

    def model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name=self.model_key,
            model_id=str(self.config.model_id or _DEFAULT_MODELS[self.model_key]),
            model_revision=self.config.revision,
            tokenizer_id=None,
            device="remote (BioNeMo NIM)",
            dtype=self.config.dtype,
            licence="NVIDIA BioNeMo service/container terms (deployment-specific)",
            citation="NVIDIA BioNeMo (https://docs.nvidia.com/bionemo-framework)",
            limitations=[
                f"Remote provider: base URL from ENZYME_X_BIONEMO_ENDPOINT; key via "
                f"${self.api_key_env} (name only recorded, value never stored).",
                "Endpoint path/response accepted shapes are deployment defaults; "
                "confirm against your NIM OpenAPI spec.",
                "Embeddings are deployment-labelled and never mixed with local "
                "checkpoint embedding spaces.",
            ],
        )

    def close(self) -> None:
        return None
