"""Download + import the current official PAZy assay archive (Phase 3 §3).

The archive is resolved from PAZy's machine-readable manifest at call time
(never a hardcoded snapshot), downloaded over HTTPS, verified against the
manifest SHA-256, and then imported with the existing Phase 1 importer so
experiments/publications land in the same tables with full provenance.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.orm import Session

from enzyme_x.config import Settings
from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.core.security import confined_path, validate_external_url
from enzyme_x.datasets.importers.pazy_assays import PAZyAssayImporter
from enzyme_x.services.ingestion import IngestionService

MANIFEST_URL = "https://www.pazy.eu/downloads/pazy_polymer_assays_manifest.json"
ARCHIVE_BASE = "https://www.pazy.eu"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_latest_archive(*, timeout: float = 60.0) -> dict[str, Any]:
    """Fetch the PAZy manifest and return the ``latest`` archive entry."""
    validate_external_url(MANIFEST_URL, resolve=False)
    try:
        response = httpx.get(MANIFEST_URL, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        manifest = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise EnzymeXError(f"could not fetch PAZy manifest: {exc}") from exc
    latest = manifest.get("latest") if isinstance(manifest, dict) else None
    if not isinstance(latest, dict) or not latest.get("url"):
        raise EnzymeXError("PAZy manifest did not contain a usable 'latest' archive entry")
    return latest


def download_latest_archive(settings: Settings, *, timeout: float = 120.0) -> dict[str, Any]:
    """Download the latest PAZy archive, verify SHA-256, store under datasets/."""
    entry = resolve_latest_archive(timeout=timeout)
    url_path = str(entry["url"])
    url = url_path if url_path.startswith("http") else f"{ARCHIVE_BASE}{url_path}"
    # Phase 7 (C-4): manifest-supplied URLs are untrusted input.
    validate_external_url(url, resolve=False, allow_private=False)
    filename = str(entry.get("filename") or Path(url_path).name or "pazy_polymer_assays.json.gz")
    try:
        response = httpx.get(url, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        payload = response.content
    except httpx.HTTPError as exc:
        raise EnzymeXError(f"could not download PAZy archive from {url}: {exc}") from exc
    checksum = _sha256_bytes(payload)
    expected = str(entry.get("sha256") or "").lower()
    if expected and checksum != expected:
        raise EnzymeXError(
            f"PAZy archive checksum mismatch: expected {expected}, got {checksum}; "
            "refusing to import unverified data"
        )
    destination = confined_path(settings.datasets_dir, filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return {
        "path": str(destination),
        "filename": filename,
        "url": url,
        "sha256": checksum,
        "verified_against_manifest": bool(expected),
        "manifest_entry": entry,
        "bytes": len(payload),
    }


def import_pazy_archive(session: Session, settings: Settings) -> dict[str, Any]:
    """Download the latest PAZy archive and import it via Phase 1 tooling."""
    downloaded = download_latest_archive(settings)
    importer = PAZyAssayImporter(IngestionService(session))
    result = importer.import_file(
        downloaded["path"],
        source_url=str(downloaded["manifest_entry"].get("url") or downloaded["url"]),
    )
    return {"download": downloaded, "import": result}
