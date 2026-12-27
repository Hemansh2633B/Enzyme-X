"""Content-addressed cache keys and atomic artifact writes.

Cache identity rules (Sprint 2/3 governance):

- Embedding artifacts are keyed on the sequence SHA-256 plus model id,
  model revision, tokenizer revision, layer, pooling, windowing and
  precision. Two different checkpoints (or two different layers of one
  checkpoint) can therefore never collide or be silently mixed.
- Structure artifacts are keyed on the sequence SHA-256 plus model id,
  model revision, generation settings, MSA/template/input checksums and
  seeds, so re-running after a checkpoint or settings change produces a
  new artifact instead of overwriting the old prediction.
- Writes are atomic (temporary file + ``os.replace``): a crash mid-write
  can never leave a truncated artifact that looks complete. By default an
  existing artifact with different bytes is never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sequence_sha256(sequence: str) -> str:
    """SHA-256 of an (already normalized) protein sequence string."""
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def canonical_json(payload: Any) -> str:
    """Deterministic JSON encoding used for cache-key material."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def embedding_cache_key(
    *,
    sequence_digest: str,
    model_id: str,
    model_revision: str | None,
    tokenizer_revision: str | None,
    layer_index: int | None,
    pooling: str,
    window_max_residues: int,
    window_overlap: int,
    precision: str,
) -> str:
    """SHA-256 cache key binding an embedding to its full identity."""
    material = {
        "kind": "embedding",
        "sequence_sha256": sequence_digest,
        "model_id": model_id,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "layer_index": layer_index,
        "pooling": pooling,
        "window": [window_max_residues, window_overlap],
        "precision": precision,
    }
    return sha256_hex(canonical_json(material).encode("utf-8"))


def structure_cache_key(
    *,
    sequence_digest: str,
    model_id: str,
    model_revision: str | None,
    settings: dict[str, Any],
    msa_checksum: str | None = None,
    template_checksum: str | None = None,
    input_checksum: str | None = None,
    seeds: tuple[int, ...] = (),
) -> str:
    """SHA-256 cache key binding a predicted structure to its inputs.

    ``settings`` must contain every generation-affecting option (diffusion
    steps, sampling count, recycling/loop counts, precision, ...); seeds
    are part of the identity so stochastic runs stay reproducible and
    distinguishable.
    """
    material = {
        "kind": "structure",
        "sequence_sha256": sequence_digest,
        "model_id": model_id,
        "model_revision": model_revision,
        "settings": settings,
        "msa_checksum": msa_checksum,
        "template_checksum": template_checksum,
        "input_checksum": input_checksum,
        "seeds": list(seeds),
    }
    return sha256_hex(canonical_json(material).encode("utf-8"))


def atomic_write_bytes(path: str | Path, data: bytes, *, overwrite: bool = False) -> str:
    """Write ``data`` to ``path`` atomically; return its SHA-256.

    The bytes land in a sibling temporary file first and are moved into
    place with :func:`os.replace`, so readers only ever see complete
    files. When the destination already exists with different content and
    ``overwrite`` is false, :class:`FileExistsError` is raised — old
    predictions are never silently replaced by new computations.
    """
    target = Path(path)
    digest = sha256_hex(data)
    if target.exists() and not overwrite:
        existing = sha256_hex(target.read_bytes())
        if existing == digest:
            return digest
        raise FileExistsError(
            f"artifact already exists with different content: {target} "
            f"(existing sha256={existing}, new sha256={digest}); "
            "pass overwrite=True only for intentional replacement"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        tmp.write_bytes(data)
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return digest
