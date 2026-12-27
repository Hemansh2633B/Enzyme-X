"""HPC execution support (Phase 7): discovery, planning, workers, manifests.

Scheduler/container artefacts live in the top-level ``hpc/`` directory;
this package is the importable engine that runs inside them.
"""

from enzyme_x.hpc.hardware import discover_hardware, resource_plan
from enzyme_x.hpc.manifest import build_experiment_manifest, seal_and_write_manifest
from enzyme_x.hpc.planning import plan_batches, shard_batches
from enzyme_x.hpc.worker import (
    ShardItem,
    load_jsonl_items,
    run_embedding_shard,
    run_embedding_shards_parallel,
)

__all__ = [
    "ShardItem",
    "build_experiment_manifest",
    "discover_hardware",
    "load_jsonl_items",
    "plan_batches",
    "resource_plan",
    "run_embedding_shard",
    "run_embedding_shards_parallel",
    "seal_and_write_manifest",
    "shard_batches",
]
