# Protein intelligence API

Base path `/api/v1` (unchanged from Phase 1; all Phase 1 routes intact).
New Phase 2 routes are read-mostly, plus three explicit action endpoints.
Errors use the standard FastAPI shape; unknown proteins return `404`.

## Per-protein reads

| Endpoint | Description |
|---|---|
| `GET /proteins/{id}/sequence-analysis` | Fresh validation report for the stored sequence (no persistence side-effect) |
| `GET /proteins/{id}/features` | Stored physicochemical descriptors; computes + persists on first call if absent |
| `GET /proteins/{id}/embeddings` | Embedding records (model, resolved revision, dimension, artifact path/checksum, chunk flag) |
| `GET /proteins/{id}/structures` | Structures with classification, experimental/confidence metadata, and analyses |
| `GET /proteins/{id}/intelligence` | Consolidated profile (see `feature-store.md`) |

`{id}` accepts the internal id or a UniProt accession.

## Actions

| Endpoint | Description |
|---|---|
| `POST /proteins/{id}/analyze` | Run validation + descriptor extraction (body: `{"save": true}`) |
| `POST /proteins/{id}/structures/search` | Search RCSB/AlphaFold (body: `sources`, `include_sequence_search`, `limit`); results persisted |
| `POST /proteins/{id}/structures/download` | Download coordinates to the derived cache (body: `source`, `external_id`, `model_version?`) |
| `POST /proteins/{id}/structures/analyze` | Parse + align a downloaded structure (same body) |
| `POST /embeddings/generate` | **Non-blocking**: queues a resumable batch |

### `POST /embeddings/generate`

```json
{"protein_ids": ["A0A0K8P6T7"], "model_name": "esm2", "force": false}
```

or `{"all_with_sequence": true}`. Returns `202` immediately with
`{"execution_id", "status": "queued", "input_count", "model_name"}`; the
batch runs in a background task with its own session. Poll
`GET /model-executions` for status/counts. Completed embeddings are
reused on re-submission (content-addressed cache).

## Models & executions

| Endpoint | Description |
|---|---|
| `GET /models` | Registry definitions + install/configuration status (no loading) |
| `GET /model-executions` | Recent execution rows (`limit`/`offset`) with status, counts, timestamps |

## Example

```bash
curl -X POST localhost:8000/api/v1/embeddings/generate \
  -H 'Content-Type: application/json' \
  -d '{"protein_ids":["A0A0K8P6T7"],"model_name":"fixture-test"}'
curl localhost:8000/api/v1/model-executions
curl localhost:8000/api/v1/proteins/A0A0K8P6T7/intelligence
```

## Sprint 2/3 endpoints

- `GET /api/v1/models/{model_key}` — typed model card with probe result;
  unknown keys return 404. Probes never download and never expose secrets.
- `GET /api/v1/tools/status` — availability map for Foldseek/DSSP/FreeSASA/
  HMMER/InterProScan/MMseqs2 (paths are host paths, reported by name only
  via registry probes).
- `GET /api/v1/proteins/{id}/multimodal` — grouped multimodal profile
  (see MULTIMODAL_PROTEIN_PROFILES.md); absent modalities are reported,
  not imputed.
- `POST /api/v1/proteins/{id}/structures/features`
  `{source, external_id, model_version, include_dssp, include_freesasa}`
  — extracts versioned structural features; predicted (pLDDT) and
  experimental (B-factor) confidence namespaces stay separate.

Structure *prediction* intentionally has no HTTP endpoint: it is a
GPU/long-running operation exposed via CLI/HPC workers.

## Sprint 4+5 endpoints

- `GET /api/v1/hpc/resources?workload=&n_items=` — resource-aware plan (read-only).
- `GET /api/v1/hpc/jobs` — recorded job manifests + execution report (read-only).
- `GET /api/v1/hpc/jobs/{job_id}` — one job + task state.
- `POST /api/v1/hpc/jobs/{job_id}/cancel` — cancel queued local job (409 if finished).
- `GET /api/v1/hpc/benchmarks` — last persisted benchmark report (never executes inline).
- `GET /api/v1/prediction/experiments` — experiment registry over training runs.
- `GET /api/v1/prediction/experiments/{run_id}` — sealed experiment manifest.
- `POST /api/v1/prediction/comparisons` — equivalence-checked run comparison.
- `POST /api/v1/prediction/optimization` — bounded Optuna study on training rows only.
- `GET /api/v1/prediction/uncertainty/methods` — method catalogue + validity audit.
- `GET /api/v1/prediction/uncertainty/runs/{run_id}` — coverage audit from stored OOF.

## Sprint 6 endpoints

- `GET /api/v1/active-learning/strategies` — strategy catalogue + guardrails.
- `GET /api/v1/active-learning/benchmarks` — persisted retrospective evaluations.
- `POST /api/v1/active-learning/benchmarks` — run + persist multi-seed benchmark (bounded).
- `GET /api/v1/research/iterations` / `GET /api/v1/research/iterations/{id}` — iteration list/export.
- `GET /api/v1/research/tasks` — research tasks by session/status.
- `GET /api/v1/research/gaps` — knowledge gaps by session/status.
- `GET|POST /api/v1/research/comparisons` — confound-flagged iteration comparisons.
