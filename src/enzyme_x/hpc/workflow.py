"""Dependency-aware research workflow orchestration (Sprint 4B).

A workflow is a DAG of stages; each stage maps to one or more
:class:`TaskSpec`\\ s executed through a scheduler. Runs are resumable:
stages whose task artifacts validate are reused, downstream stages of a
failed stage are blocked (never silently skipped), and every run writes
one sealed workflow manifest.

Engine decision (documented in WORKFLOW_ORCHESTRATION.md): Enzyme-X uses
this internal DAG runner — itself scheduler-backed (local/Slurm) — rather
than adding Snakemake as a core dependency. Steps here are Python-API
first (database provenance, content-addressed caches) and the existing
top-level ``hpc/workflows/Snakefile`` remains available for facilities
that prefer shell-level orchestration of the same worker entry points.
One orchestrator, not two competing ones.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enzyme_x.core.exceptions import EnzymeXError
from enzyme_x.hpc.jobs import JobRecord
from enzyme_x.hpc.manifest import canonical_sha256
from enzyme_x.hpc.scheduler import LocalScheduler, Scheduler
from enzyme_x.hpc.tasks import TaskSpec

StageRunner = Callable[[TaskSpec, Path], list[str | Path]]


@dataclass
class Stage:
    name: str
    task_type: str
    depends_on: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    command: list[str] | None = None
    seed: int | None = None
    description: str = ""


@dataclass
class WorkflowSpec:
    workflow_id: str
    stages: list[Stage]
    description: str = ""

    def topological_levels(self) -> list[list[Stage]]:
        by_name = {s.name: s for s in self.stages}
        if len(by_name) != len(self.stages):
            raise EnzymeXError("duplicate stage names in workflow")
        for stage in self.stages:
            for dep in stage.depends_on:
                if dep not in by_name:
                    raise EnzymeXError(f"stage {stage.name!r} depends on unknown stage {dep!r}")
        levels: list[list[Stage]] = []
        placed: set[str] = set()
        remaining = dict(by_name)
        while remaining:
            ready = [s for s in remaining.values() if all(dep in placed for dep in s.depends_on)]
            if not ready:
                raise EnzymeXError(
                    f"workflow {self.workflow_id!r} has a dependency cycle involving "
                    f"{sorted(remaining)}"
                )
            ready.sort(key=lambda s: s.name)
            levels.append(ready)
            for stage in ready:
                placed.add(stage.name)
                del remaining[stage.name]
        return levels

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "description": self.description,
            "stages": [
                {
                    "name": s.name,
                    "task_type": s.task_type,
                    "depends_on": list(s.depends_on),
                    "config": s.config,
                    "inputs": s.inputs,
                    "command": s.command,
                    "seed": s.seed,
                    "description": s.description,
                }
                for s in self.stages
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> WorkflowSpec:
        stages = [
            Stage(
                name=str(s["name"]),
                task_type=str(s["task_type"]),
                depends_on=list(s.get("depends_on") or []),
                config=dict(s.get("config") or {}),
                inputs=dict(s.get("inputs") or {}),
                command=list(s["command"]) if s.get("command") else None,
                seed=s.get("seed"),
                description=str(s.get("description") or ""),
            )
            for s in payload.get("stages") or []
        ]
        return cls(
            workflow_id=str(payload["workflow_id"]),
            stages=stages,
            description=str(payload.get("description") or ""),
        )


def _task_for_stage(workflow_id: str, stage: Stage) -> TaskSpec:
    return TaskSpec(
        task_type=stage.task_type,
        config=dict(stage.config),
        inputs=dict(stage.inputs),
        seed=stage.seed,
        workflow_id=workflow_id,
        stage=stage.name,
        command=list(stage.command) if stage.command else None,
    )


class WorkflowRunner:
    """Execute a WorkflowSpec through a scheduler with resume + manifests."""

    def __init__(self, scheduler: Scheduler, *, run_dir: str | Path) -> None:
        self.scheduler = scheduler
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        spec: WorkflowSpec,
        *,
        runners: dict[str, StageRunner] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        runners = runners or {}
        levels = spec.topological_levels()
        stage_records: dict[str, Any] = {}
        blocked: set[str] = set()
        started_at = datetime.now(UTC).isoformat()

        for level_index, level in enumerate(levels):
            for stage in level:
                if any(
                    dep in blocked or stage_records.get(dep, {}).get("status") == "failed"
                    for dep in stage.depends_on
                ):
                    stage_records[stage.name] = {
                        "status": "blocked",
                        "reason": "upstream stage failed or was blocked",
                        "depends_on": stage.depends_on,
                    }
                    blocked.add(stage.name)
                    continue
                task = _task_for_stage(spec.workflow_id, stage)
                runner = runners.get(stage.name)
                record: JobRecord = self.scheduler.submit(task, runner, wait=True)
                reused = bool(
                    record.manifest_path
                    and record.status == "completed"
                    and (record.attempts or 0) == 0
                )
                stage_records[stage.name] = {
                    "status": record.status,
                    "job_id": record.job_id,
                    "task_id": record.task_id,
                    "level": level_index,
                    "reused": reused,
                    "error": record.error,
                    "manifest_path": record.manifest_path,
                }
                if record.status != "completed":
                    blocked.add(stage.name)

        manifest: dict[str, Any] = {
            "workflow_id": spec.workflow_id,
            "description": spec.description,
            "started_at": started_at,
            "ended_at": datetime.now(UTC).isoformat(),
            "status": "completed" if not blocked else "failed",
            "stages": stage_records,
            "n_blocked": len(blocked),
            "spec": spec.to_dict(),
        }
        manifest["manifest_sha256"] = canonical_sha256(manifest)
        path = self.run_dir / f"workflow-{spec.workflow_id}.json"
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        tmp.replace(path)
        manifest["_manifest_path"] = str(path)
        return manifest

    def status(self, workflow_id: str) -> dict[str, Any] | None:
        path = self.run_dir / f"workflow-{workflow_id}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None


def build_research_workflow(
    *,
    target_key: str = "tpa_release",
    embedding_model: str = "esm2-650m",
    structure_engine: str = "openfold3",
    sequence_file: str = "sequences.jsonl",
    workflow_id: str = "enzyme-x-research",
) -> WorkflowSpec:
    """The standard evidence-to-model chain as declarative command stages.

    Stages are thin wrappers around existing, tested CLI entry points —
    the workflow engine schedules and tracks them; the science stays in
    the services. Artifact caching is by task identity (config+inputs),
    so re-runs skip unchanged stages automatically.
    """
    cli = ["enzyme-x"]
    return WorkflowSpec(
        workflow_id=workflow_id,
        description=(
            "PAZy-derived dataset → embeddings → structures → structural "
            "features → multimodal dataset → training → evaluation → report. "
            "Each stage is a thin wrapper around existing CLI entry points."
        ),
        stages=[
            Stage(
                name="dataset_build",
                task_type="feature_generation",
                config={"target": target_key},
                command=[*cli, "prediction", "data", "build", target_key],
                description="Build/version the modelling dataset for the target.",
            ),
            Stage(
                name="embedding_generation",
                task_type="embedding",
                depends_on=["dataset_build"],
                config={"model": embedding_model, "input": sequence_file},
                command=[
                    "python3",
                    "-m",
                    "enzyme_x.hpc.worker",
                    "--input",
                    sequence_file,
                    "--model",
                    embedding_model,
                    "--out",
                    "derived/embeddings-shard",
                    "--workers",
                    "1",
                ],
                description=(
                    "Artifact-based embedding shards (one worker per GPU when provisioned)."
                ),
            ),
            Stage(
                name="structure_prediction",
                task_type="structure_prediction",
                depends_on=["embedding_generation"],
                config={"engine": structure_engine},
                command=[
                    *cli,
                    "structures",
                    "predict",
                    "__PROTEIN_ID__",
                    "--engine",
                    structure_engine,
                ],
                description=(
                    "Predict missing structures (retrieval/cache first inside the service)."
                ),
            ),
            Stage(
                name="structural_features",
                task_type="structural_features",
                depends_on=["structure_prediction"],
                config={"include_dssp": False, "include_freesasa": False},
                command=[
                    *cli,
                    "structures",
                    "features",
                    "__PROTEIN_ID__",
                    "--source",
                    structure_engine,
                    "--external-id",
                    "__EXTERNAL_ID__",
                ],
                description="Versioned structural descriptors per stored structure.",
            ),
            Stage(
                name="training",
                task_type="training",
                depends_on=["structural_features"],
                config={"target": target_key},
                command=[*cli, "prediction", "train", "--target", target_key],
                description="Group-aware cross-validated training (leakage-safe pipelines).",
            ),
            Stage(
                name="evaluation",
                task_type="evaluation",
                depends_on=["training"],
                config={"target": target_key},
                command=[*cli, "prediction", "ablation", "--target", target_key],
                description="Feature-block ablation + independent evaluation summaries.",
            ),
            Stage(
                name="report",
                task_type="evaluation",
                depends_on=["evaluation"],
                config={"target": target_key},
                command=[*cli, "prediction", "runs", "--target", target_key],
                description="Run registry summary feeding the research report.",
            ),
        ],
    )


def build_demo_workflow(workflow_id: str = "demo") -> WorkflowSpec:
    """Tiny pure-command workflow proving the engine end-to-end locally."""
    py = "import sys,pathlib;pathlib.Path(sys.argv[1]).write_text(sys.argv[2])"
    return WorkflowSpec(
        workflow_id=workflow_id,
        description="Three-stage local proof workflow (command tasks).",
        stages=[
            Stage(
                name="extract",
                task_type="generic_command",
                command=["python3", "-c", py, "extract.txt", "hello"],
                config={"value": "hello"},
            ),
            Stage(
                name="transform",
                task_type="generic_command",
                depends_on=["extract"],
                command=["python3", "-c", py, "transform.txt", "HELLO"],
                config={"value": "HELLO"},
            ),
            Stage(
                name="summarize",
                task_type="generic_command",
                depends_on=["transform"],
                command=["python3", "-c", py, "summary.txt", "done"],
                config={"value": "done"},
            ),
        ],
    )


def local_scheduler_for(settings: Any) -> LocalScheduler:
    from enzyme_x.config import Settings

    resolved: Settings = settings
    base = resolved.data_dir / "hpc"
    return LocalScheduler(base / "jobs", base / "tasks")
