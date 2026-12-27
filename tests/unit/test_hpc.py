"""HPC subsystem tests (Phase 7): discovery, planning, worker, manifest.

Everything runs with the fixture embedding model — no GPU, torch, Slurm or
network needed, and no synthetic result is presented as biological evidence.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from enzyme_x.hpc.hardware import discover_hardware, resource_plan
from enzyme_x.hpc.manifest import build_experiment_manifest, seal_and_write_manifest
from enzyme_x.hpc.planning import plan_batches, shard_batches
from enzyme_x.hpc.worker import (
    ShardItem,
    run_embedding_shard,
    run_embedding_shards_parallel,
)
from enzyme_x.model_zoo import create_adapter


def test_hardware_discovery_is_graceful() -> None:
    hw = discover_hardware()
    assert hw["cpu_count"] is not None and hw["cpu_count"] >= 1
    assert isinstance(hw["gpus"], list)
    assert "sbatch" in hw["schedulers"]
    assert "mmseqs" in hw["tools"]
    plan = resource_plan(hw)
    assert plan["workloads"]["sequence_embedding_generation"]["fallback"]
    assert "tree_regression" in plan["workloads"]


def test_plan_batches_respects_residue_budget() -> None:
    lengths = [100, 9000, 100, 100, 5000, 100]
    batches = plan_batches(lengths, max_residues_per_batch=1000, max_batch_size=32)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(len(lengths)))
    for batch in batches:
        total = sum(lengths[i] for i in batch)
        # Only a singleton may exceed the budget (over-long sequence).
        assert len(batch) == 1 or total <= 1000


def test_shard_batches_balances_load() -> None:
    lengths = [900, 800, 700, 100, 100, 100, 100]
    batches = plan_batches(lengths, max_residues_per_batch=1000, max_batch_size=4)
    shards = shard_batches(batches, lengths, n_workers=2)
    assert len(shards) == 2
    loads = [sum(lengths[i] for b in shard for i in b) for shard in shards]
    assert abs(loads[0] - loads[1]) <= 900  # largest single item bound


def _items(n: int = 6) -> list[ShardItem]:
    seq = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP"
    return [ShardItem(item_id=f"p{i}", sequence=seq[i:] + seq[:i]) for i in range(n)]


def test_worker_creates_checksummed_artifacts_and_resumes(tmp_path) -> None:
    adapter = create_adapter("fixture-test")
    out = tmp_path / "shard"
    summary = run_embedding_shard(_items(), adapter, out)
    assert summary["evidence_class"] == "computational"
    assert summary["created"] == 6
    assert summary["failed"] == 0
    manifest = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 6
    for row in manifest:
        artifact = out / row["artifact"]
        assert artifact.exists()
        assert np.load(artifact, allow_pickle=False).shape[0] == row["dimension"]
    # Second run: everything reused, nothing recreated.
    summary2 = run_embedding_shard(_items(), adapter, out)
    assert summary2["reused"] == 6
    assert summary2["created"] == 0


def test_worker_recomputes_corrupt_artifact(tmp_path) -> None:
    adapter = create_adapter("fixture-test")
    out = tmp_path / "shard"
    run_embedding_shard(_items(2), adapter, out)
    victim = next(out.glob("*.npy"))
    victim.write_bytes(b"corrupt")
    summary = run_embedding_shard(_items(2), adapter, out)
    assert summary["created"] == 1
    assert summary["reused"] == 1
    adapter.close()


def test_worker_parallel_shards(tmp_path) -> None:
    summary = run_embedding_shards_parallel(
        _items(12), model_key="fixture-test", out_root=tmp_path / "root", n_workers=2
    )
    assert summary["input_count"] == 12
    assert summary["created"] + summary["reused"] == 12
    assert summary["failed"] == 0
    assert (tmp_path / "root" / "combined-summary.json").exists()


def test_manifest_sealing(tmp_path) -> None:
    manifest = build_experiment_manifest(
        experiment_id="exp-test-1",
        operation="fixture-embedding-benchmark",
        config={"model": "fixture-test"},
        seed=42,
    )
    assert manifest["evidence_class"] == "computational"
    assert "hardware" in manifest
    path = tmp_path / "manifest.json"
    sealed = seal_and_write_manifest(manifest, path)
    assert sealed["manifest_sha256"]
    on_disk = json.loads(path.read_text())
    assert on_disk["experiment_id"] == "exp-test-1"


def test_worker_rejects_empty_sequence_without_fabricating(tmp_path) -> None:
    adapter = create_adapter("fixture-test")
    summary = run_embedding_shard(
        [ShardItem(item_id="empty", sequence=""), ShardItem(item_id="ok", sequence="MKTAYIAK")],
        adapter,
        tmp_path / "s",
    )
    assert summary["failed"] == 1
    assert summary["created"] == 1
    adapter.close()


@pytest.mark.parametrize("n_workers", [0, -1])
def test_shard_batches_validates_workers(n_workers: int) -> None:
    with pytest.raises(ValueError):
        shard_batches([[0]], [10], n_workers=n_workers)
