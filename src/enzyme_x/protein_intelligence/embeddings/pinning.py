"""Pinned embedding-model revisions (WP1).

A checkpoint fetched at ``revision=None`` means *whatever the upstream repository holds today*: the
same command can produce different vectors after an upstream push, so a reported metric would no
longer refer to the same numbers. This module makes a pinned commit hash the default for anything
that writes an artifact, and refuses placeholder values.

Rules:

* a pin is a git-like hex commit (7–40 hex characters) — ``latest``, ``main``, ``HEAD`` and the
  empty string are rejected, not silently accepted;
* a model with no pin raises :class:`UnpinnedModelError` unless the caller explicitly opts into
  an unpinned run, and the unpinned run is recorded as a **limitation** on the embedding
  metadata/export rather than being described as reproducible;
* pins live in ``configs/model_pins.json`` so they are reviewable in a diff and cannot drift with
  environment variables.

The pins are **not** filled in here: this environment has no network access to the model hub, and
inventing a commit hash would be fabrication. Fill them from a networked host with
``enzyme-x models pin <model-id>`` and commit the resulting file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError

PIN_FILE = "configs/model_pins.json"
PIN_SCHEMA = "enzyme-x.model-pins/1"
_REVISION_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")
_PLACEHOLDERS = {"latest", "main", "master", "head", "default", "", "none", "null"}


class UnpinnedModelError(EnzymeXError):
    """The model has no pinned revision and the caller forbade unpinned runs."""


class InvalidPinError(EnzymeXError):
    """A pin value is not a commit hash (or is a moving ref such as ``latest``)."""


def resolve_pin_path(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path)
    root = Path(__file__).resolve().parents[3]
    candidate = root / PIN_FILE
    if candidate.exists():
        return candidate
    return Path.cwd() / PIN_FILE


def load_pins(path: Path | str | None = None) -> dict[str, Any]:
    pin_path = resolve_pin_path(path)
    if not pin_path.exists():
        return {"schema": PIN_SCHEMA, "models": {}}
    payload = json.loads(pin_path.read_text(encoding="utf-8"))
    payload.setdefault("schema", PIN_SCHEMA)
    payload.setdefault("models", {})
    return payload


def validate_revision(model_id: str, revision: str | None) -> str:
    """Return a clean commit hash or raise :class:`InvalidPinError`."""

    text = (revision or "").strip()
    if text.lower() in _PLACEHOLDERS:
        raise InvalidPinError(
            f"{model_id}: revision {revision!r} is a moving reference, not a pin; "
            "record the commit hash from the hub (e.g. `huggingface-cli scan-cache`)."
        )
    if not _REVISION_PATTERN.match(text):
        raise InvalidPinError(
            f"{model_id}: revision {revision!r} is not a 7–40 character hex commit hash"
        )
    return text


def pinned_revision(
    model_id: str,
    *,
    pins: dict[str, Any] | None = None,
    allow_unpinned: bool = False,
) -> str | None:
    """Return the pinned revision for ``model_id`` or fail closed.

    ``allow_unpinned=True`` returns ``None`` (the caller must then record a limitation).
    """

    models = (pins or load_pins()).get("models", {})
    entry = models.get(model_id) or {}
    revision = entry.get("revision")
    if not revision:
        if allow_unpinned:
            return None
        raise UnpinnedModelError(
            f"no pinned revision for {model_id}: embeddings would be 'latest' and not "
            f"reproducible. Record one in {PIN_FILE} (or pass allow_unpinned=True and report "
            "the run as unpinned)."
        )
    return validate_revision(model_id, str(revision))


def revision_limitations(model_id: str, resolved: str | None) -> list[str]:
    """Human-readable limitations for an embedding provenance record.

    A revision only counts as pinned when it is a commit hash: a branch name, a tag or a
    placeholder can be moved upstream, so it does not identify an artifact either.
    """

    text = (resolved or "").strip()
    if text.lower() not in _PLACEHOLDERS and _REVISION_PATTERN.match(text):
        return []
    return [
        f"Embedding model {model_id} was loaded without a pinned revision "
        f"(resolved: {text or 'latest'}). The same command can produce different vectors "
        "after an upstream model update, so these embeddings identify no fixed artifact; pin a "
        f"commit hash in {PIN_FILE} before publishing a metric."
    ]


def record_pin(
    model_id: str,
    revision: str,
    *,
    source: str,
    path: Path | str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Add or replace one pin, validating the value; returns the updated payload."""

    clean = validate_revision(model_id, revision)
    pin_path = resolve_pin_path(path)
    payload = load_pins(pin_path)
    models = payload.setdefault("models", {})
    entry = dict(models.get(model_id) or {})
    entry.update({"revision": clean, "source": source})
    if note:
        entry["note"] = note
    models[model_id] = entry
    pin_path.parent.mkdir(parents=True, exist_ok=True)
    pin_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def pin_status(
    model_ids: list[str] | None = None, *, path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Status rows for the CLI: which models are pinned, which would block an export."""

    payload = load_pins(path)
    models = payload.get("models", {})
    ids = model_ids or sorted(models)
    rows: list[dict[str, Any]] = []
    for model_id in ids:
        entry = models.get(model_id) or {}
        revision = entry.get("revision")
        try:
            pinned = bool(revision) and bool(validate_revision(model_id, str(revision)))
            problem = None
        except InvalidPinError as exc:
            pinned = False
            problem = str(exc)
        rows.append(
            {
                "model_id": model_id,
                "pinned": pinned,
                "revision": revision,
                "source": entry.get("source"),
                "note": entry.get("note"),
                "problem": problem,
                "pin_file": str(resolve_pin_path(path)),
            }
        )
    return rows
