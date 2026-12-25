"""File parsers for evidence imports: CSV / TSV / JSON (§14)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS = {"csv", "tsv", "json"}


def detect_format(filename: str) -> str:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix in SUPPORTED_FORMATS:
        return suffix
    raise ValueError(f"unsupported import format {suffix!r}; supported: csv, tsv, json")


def parse_table(raw: bytes, fmt: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (fields, rows). JSON accepts a list of objects or {results|records|data: [...]}."""
    text = raw.decode("utf-8-sig")
    if fmt in {"csv", "tsv"}:
        delimiter = "\t" if fmt == "tsv" else ","
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        fields: list[str] = list(reader.fieldnames or [])
        rows: list[dict[str, Any]] = [
            dict(row) for row in reader if any(v not in (None, "") for v in row.values())
        ]
        return fields, rows
    if fmt == "json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            for key in ("results", "records", "data", "experiments", "rows"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(
                "JSON import must be a list of records (or wrap one under results/records/data)"
            )
        fields = []
        rows = []
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError("JSON import records must be objects")
            rows.append(item)
            for key in item:
                if key not in fields:
                    fields.append(key)
        return fields, rows
    raise ValueError(f"unsupported format {fmt!r}")
