# Artifact Architecture

## Principle

Distributed workers must not write concurrently into a shared SQLite
database. Workers produce **immutable, independently verifiable
outputs**; a central coordinator validates them and performs controlled
ingestion into the relational database, which remains the authoritative
scientific record.

## Artifact manifest (per task)

```json
{
  "task_id": "content-digest",
  "task_type": "embedding",
  "stage": "embedding_generation",
  "workflow_id": "enzyme-x-research",
  "config": {},
  "inputs": {"sequences": "sha256:..."},
  "seed": 42,
  "execution_status": "completed",
  "hardware": {},
  "software_versions": {},
  "artifacts": [{"path": "...", "sha256": "...", "bytes": 123}],
  "output_checksums": {"file.npy": "sha256:..."},
  "runtime_seconds": 12.3,
  "manifest_sha256": "sealed-over-the-manifest-itself"
}
```

The example above is a schema illustration. Real manifests are written
by `hpc/tasks.build_artifact_manifest`, sealed with a canonical
SHA-256, and stored atomically (`tmp` + rename) next to the outputs.

## Formats

- JSONL manifests (embedding shards: one record per item + summary)
- `.npy` numerical artifacts (embeddings), `.json` metadata
- structure files (mmCIF/PDB) from prediction services
- model artifacts (pickled pipelines under the prediction run dirs,
  checksum-recorded in the training-run record)

Parquet is supported by the stack (pandas/pyarrow where installed) for
tabular intermediates; the engine's own records stay JSON/JSONL so they
remain readable with the standard library alone.

## Validation and ingestion

`validate_manifest()` recomputes every checksum and the manifest seal;
the coordinator ingests only artifacts that validate. Duplicate-task
prevention comes from task identity: identical (type, config, inputs,
seed) ⇒ identical `task_id` ⇒ one artifact set, reused everywhere.

## Storage portability

Paths in manifests are stored as written by the producer; validation
accepts a `base_dir` rebasing for shared/scratch filesystems. Nothing
assumes a particular mount layout — facility scratch is configuration.
