"""Run storage on the filesystem.

A stored run is a directory: the full record as JSON, the per-task system outputs as raw
artefacts, and the rendered report. Everything a reviewer needs to re-derive a score is on
disk, which is what makes a number in a report checkable six months later.

The store is deliberately dumb — no database, no index beyond the directory listing — because
runs are few, immutable, and compared by id.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import DataValidationError
from enzyme_x.evaluation.contracts import RunRecord, SystemOutput
from enzyme_x.logging import get_logger

logger = get_logger(__name__)

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")
RECORD_FILE = "record.json"
RAW_DIR = "raw"
REPORT_FILE = "report.md"


class EvaluationStore:
    """Directory-backed store of evaluation runs."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    # -- layout -----------------------------------------------------------
    def _path_for(self, run_id: str) -> Path:
        if not RUN_ID_RE.fullmatch(str(run_id)):
            raise DataValidationError(f"invalid run id: {run_id!r}")
        return self.root / str(run_id)

    def exists(self, run_id: str) -> bool:
        return (self._path_for(run_id) / RECORD_FILE).is_file()

    # -- write ------------------------------------------------------------
    def save(
        self,
        record: RunRecord,
        *,
        raw: dict[str, SystemOutput] | None = None,
        report: str | None = None,
    ) -> Path:
        target = self._path_for(record.manifest.run_id)
        if target.exists():
            raise DataValidationError(
                f"run {record.manifest.run_id!r} is already stored; runs are immutable"
            )
        target.mkdir(parents=True, exist_ok=False)
        (target / RECORD_FILE).write_text(record.model_dump_json(indent=2), encoding="utf-8")
        if raw:
            raw_dir = target / RAW_DIR
            raw_dir.mkdir(exist_ok=True)
            for task_id, output in raw.items():
                if not RUN_ID_RE.fullmatch(str(task_id)):
                    raise DataValidationError(f"invalid task id for raw storage: {task_id!r}")
                (raw_dir / f"{task_id}.json").write_text(
                    output.model_dump_json(indent=2), encoding="utf-8"
                )
        if report is not None:
            (target / REPORT_FILE).write_text(report, encoding="utf-8")
        logger.info("evaluation run %s stored at %s", record.manifest.run_id, target)
        return target

    def write_report(self, run_id: str, report: str) -> Path:
        target = self._path_for(run_id) / REPORT_FILE
        if not target.parent.is_dir():
            raise DataValidationError(f"run {run_id!r} is not stored")
        target.write_text(report, encoding="utf-8")
        return target

    # -- read -------------------------------------------------------------
    def load(self, run_id: str) -> RunRecord:
        path = self._path_for(run_id) / RECORD_FILE
        if not path.is_file():
            raise DataValidationError(f"run {run_id!r} is not stored")
        return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def load_raw(self, run_id: str, task_id: str) -> SystemOutput:
        path = self._path_for(run_id) / RAW_DIR / f"{task_id}.json"
        if not path.is_file():
            raise DataValidationError(f"no raw output for {task_id!r} in run {run_id!r}")
        return SystemOutput.model_validate_json(path.read_text(encoding="utf-8"))

    def report_text(self, run_id: str) -> str | None:
        path = self._path_for(run_id) / REPORT_FILE
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def list_runs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for directory in sorted(self.root.iterdir(), reverse=True):
            record_path = directory / RECORD_FILE
            if not directory.is_dir() or not record_path.is_file():
                continue
            try:
                payload = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):  # a half-written run must not break listing
                continue
            manifest = payload.get("manifest") or {}
            metrics = (payload.get("metrics") or {}).get("metrics") or []
            completion = next(
                (item.get("value") for item in metrics if item.get("metric") == "task_completion"),
                None,
            )
            entries.append(
                {
                    "run_id": manifest.get("run_id", directory.name),
                    "system_id": manifest.get("system_id"),
                    "system_kind": manifest.get("system_kind"),
                    "suite_version": manifest.get("suite_version"),
                    "suite_digest": manifest.get("suite_digest"),
                    "started_at": manifest.get("started_at"),
                    "n_tasks": len(payload.get("results") or []),
                    "task_completion": completion,
                }
            )
            if len(entries) >= limit:
                break
        return entries

    def latest(self) -> RunRecord | None:
        runs = self.list_runs(limit=1)
        return self.load(runs[0]["run_id"]) if runs else None

    def delete(self, run_id: str) -> None:
        """Remove one run. Exposed for tests and for pruning local scratch runs only."""

        target = self._path_for(run_id)
        if target.is_dir():
            shutil.rmtree(target)


__all__ = ["RECORD_FILE", "REPORT_FILE", "RUN_ID_RE", "EvaluationStore"]
