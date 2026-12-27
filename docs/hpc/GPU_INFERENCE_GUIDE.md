# GPU Inference Guide (Sprint 2/3 engines)

How to run the gated foundation/structure engines on real GPU hosts.
Nothing in this guide has been executed on GPU in the development sandbox
(no GPU present); any runtime numbers quoted from upstream are labelled as such.
Provision per MODEL_INSTALLATION.md, then follow the runbooks below.

## Principles

1. **Probe first**: `enzyme-x models probe <key>` must say `ready: true`.
2. **Pin everything**: checkpoint revision + seeds + device recorded in
   provenance/cache keys; unpinned "latest" is for smoke tests only.
3. **Never block HTTP on inference**: structure prediction and large
   embedding jobs run via CLI/HPC workers; the API queues embedding
   executions and serves reads. Feature extraction (seconds, CPU) is the
   only synchronous addition.
4. **Fail loud, resume cheap**: interrupted batches resume from the
   content-addressed cache; identical work is never recomputed.

## ESMC embeddings on GPU

```bash
pip install 'esm>=3'                       # isolated env
export ENZYME_X_ESMC_MODEL_ID=biohub/ESMC-600M
export ENZYME_X_ESMC_REVISION=<commit>     # pin
enzyme-x embeddings generate --all --model-name esmc-600m \
    --device cuda --dtype bfloat16
```

- 300M also runs on CPU (`--device cpu`) — useful for CI-like smoke tests.
- The batch engine buckets by length; set `--batch-size` via
  `ENZYME_X_PROTEIN_BATCH_SIZE` to match VRAM (watch padding waste =
  bucket_max_len × bucket_size).
- For >2048-residue proteins, overlapping windows apply automatically;
  budget ~linearly in windows.

## ESMFold2 on GPU

```bash
enzyme-x structures predict <accession> --engine esmfold2-fast \
    --seeds 1,2,3 --device cuda
```

- `-Fast` = single-sequence (throughput). Full `esmfold2` accepts MSAs
  (upstream builder handles MSA inputs; Enzyme-X passes `msa_path` when
  provided programmatically).
- Cost drivers: `num_loops` (trunk recycles), `num_sampling_steps`
  (diffusion), `num_diffusion_samples`. Defaults (20/100/1) mirror
  upstream examples; record any deviation — it's in the cache key.
- Expect ~26 GB checkpoint download on first load; pre-warm on shared
  filesystems to avoid thundering herds (HF hub cache).

## OpenFold3 / Boltz-2 / Chai-1 (CLI engines)

```bash
enzyme-x structures predict <id> --engine openfold3 --seeds 1,2
enzyme-x interactions predict <id> --smiles CCO --engine boltz2
enzyme-x interactions predict <id> --smiles CCO --engine chai1
```

- One process per target; parallelise across GPUs/targets with the HPC
  planner. Timeouts default to `structure_tool_timeout_seconds` (3600s).
- Chai-1 downloads weights on first run — set `CHAI_DOWNLOADS_DIR` on
  shared/GPU nodes. Boltz MSA-server mode (`--use-msa-server`) needs
  network egress; default off.
- AlphaFold 3 (official) follows the same CLI pattern but only inside an
  operator-provisioned AF3 environment (MODEL_INSTALLATION.md).

## Multi-GPU / cluster notes

- Embeddings shard cleanly (length-bucketed batches are independent
  artifacts); use `hpc/worker.py` sharding + manifests as in Sprint 1.
- Structure jobs are embarrassingly parallel across targets; do not split
  a single diffusion across devices.
- Record hardware per execution (already persisted): GPU model/VRAM via
  `hpc/hardware.py` discovery joins provenance at analysis time.
- CI must never download these weights: unit/integration tests fake the
  upstream boundaries; real-inference smoke tests are opt-in markers for
  GPU runners only.
