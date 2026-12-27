# Model Resource Requirements

Guidance for provisioning (not measurements — the dev sandbox has no GPU;
upstream-scale figures are labelled as such). Verify with
`enzyme-x models probe` + `GET /api/v1/hpc/hardware` on the target host,
and re-check upstream docs before committing hardware budgets.

## Representation models

| Model | Weights on disk | Inference memory | GPU? | Notes |
|---|---|---|---|---|
| ESM-2 8M–150M | <1 GB | CPU RAM <2 GB | Optional | Smoke-test tier |
| ESM-2 650M (default) | ~2.6 GB | ~3–6 GB | Recommended | Sprint 1 baseline encoder |
| ESM-2 3B | ~12 GB | ~14 GB+ | Yes | HPC profile |
| ProtT5-XL | ~11 GB | ~12 GB+ | Yes | Token-space model |
| SaProt-650M | ~2.6 GB | ~4–6 GB | Recommended | Needs 3Di tokens input |
| ESMC-300M | ~1.3 GB | CPU OK; GPU ~2 GB | Optional | 2048-token context |
| ESMC-600M | ~2.5 GB | GPU ~4 GB | Recommended | |
| ESMC-6B | ~25 GB | GPU ~25 GB+ | Required | Also ESMFold2 trunk |
| ESM3-open | package-managed | GPU recommended | Recommended | Generative; num_steps drives cost |
| BioNeMo NIM | server-side | server-side | server-side | Client needs only network + key |

Windowing multiplies per-sequence compute roughly linearly in
ceil(length/overlap-adjusted window); batch memory scales with
batch × max_length_in_bucket — the length-bucketed engine exists precisely
to keep padding (and thus memory) near the minimum.

## Structure / interaction models

| Engine | Weights/DB on disk | GPU VRAM (typical) | RAM | Notes |
|---|---|---|---|---|
| OpenFold3 | params via `setup_openfold` | 16–80 GB by target | 32 GB+ | Subprocess; AF3-class cost |
| ESMFold2 / -Fast | ~26 GB checkpoint | ~14 GB (short, single-seq) → 80 GB (large/complex) | 25 GB CPU floor (fp32) | Diffusion steps × samples multiply time |
| AlphaFold 3 (official) | params + **up to ~1 TB genetic DBs** | CC≥8.0; 80 GB class for 5120 tokens (upstream verified) | ≥64 GB recommended | Operator-provisioned only |
| Boltz-2 | package weights | 16–80 GB by complex | 16 GB+ | MSA server mode needs network |
| Chai-1 | auto-download (package dir or `CHAI_DOWNLOADS_DIR`) | 24–80 GB (A100/H100 recommended upstream) | 16 GB+ | 5 samples default = 5× diffusion cost |

## External tools

| Tool | Disk | Runtime character |
|---|---|---|
| MMseqs2 | binary + target DBs | CPU; easy-search scales with DB size |
| Foldseek | binary (single-file builds exist) | CPU/GPU-accelerated modes upstream |
| DSSP / FreeSASA | binary | Seconds per structure |
| HMMER hmmscan | Pfam-A HMM (~100s MB) | CPU, minutes per proteome-scale input |
| InterProScan | multi-GB Java + member DBs | CPU-heavy; batch only |

## Scheduling guidance

- Embeddings: shard by length-bucketed batches across workers/GPUs
  (`hpc/planning.py`, `worker.py`); resumable via content-addressed cache.
- Structure prediction: one target per execution; parallelise across
  targets/GPUs, never by splitting a diffusion run. Record seeds.
- Keep the CPU-only core (web/API/CLI orchestration, feature engineering,
  regression) on commodity nodes; GPU nodes run only the gated engines.
- Cache everything by content key: re-runs after provisioning changes are
  free when identity matches, and provably new when it doesn't.
