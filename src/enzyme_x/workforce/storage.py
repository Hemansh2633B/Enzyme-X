"""Tiny atomic JSON document helper shared by the workforce stores.

Everything the workforce persists is a JSON document under one directory: run
contexts, project memory, the idempotency ledger, task DAGs and checkpoints. The
helper keeps writes crash-safe (write temp, ``os.replace``) and keeps each store's
in-process mutations serialised with a re-entrant lock, so a resumed run cannot
interleave with a live one inside the same process.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any


class JsonDocument:
    """One JSON file, read-on-demand, written atomically."""

    def __init__(self, path: Path, *, default: Any | None = None) -> None:
        self.path = Path(path)
        self._default: Any = {} if default is None else default
        self._lock = threading.RLock()

    def read(self) -> Any:
        with self._lock:
            if not self.path.exists():
                return json.loads(json.dumps(self._default))
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:  # pragma: no cover - corrupt file
                raise ValueError(f"{self.path} is not valid JSON: {exc}") from exc

    def write(self, payload: Any) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            body = json.dumps(payload, indent=2, sort_keys=True, default=str)
            handle, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as fh:
                    fh.write(body)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):  # pragma: no cover - replace succeeded
                    os.unlink(tmp)

    @property
    def lock(self) -> threading.RLock:
        return self._lock


class JsonDirectory:
    """A directory of JSON documents, one per key."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def document(self, key: str, *, default: Any | None = None) -> JsonDocument:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
        return JsonDocument(self.root / f"{safe}.json", default=default)

    def keys(self) -> list[str]:
        return sorted(path.stem for path in self.root.glob("*.json"))


def document_path(root: Path, key: str) -> Path:
    return JsonDirectory(root).document(key).path


__all__ = ["JsonDirectory", "JsonDocument", "document_path"]
