# Competition Demonstration (Phase 10)

> **Sprint 8 banner (2026-12-27):** this is a Sprint-4-era demo whose
> claims are explicitly fixture/synthetic-scoped. Real-data status
> (Kaggle run: corpus imported, 317 embeddings, no predictive
> generalisation demonstrated yet) is canonical in
> [../science/ENZYME_X_EVIDENCE_STATUS.md](../science/ENZYME_X_EVIDENCE_STATUS.md).
> Read this demo as a workflow tour, not as current scientific evidence.

One reproducible loop, three claims — each tied to evidence that exists
in this repository today, with unavailable measurements named as such.

## The loop (all steps executable from this checkout)

```
PAZy v4.2 parse (official fixture) → dataset audit → [embeddings via HPC
shard worker] → regression catalogue + reproducible search → active
learning (incl. Pareto) → sealed experiment manifest → dashboard
(Models & HPC view)
```

```bash
PYTHONPATH=src python3 scripts/end_to_end_example.py     # SYNTHETIC demo
enzyme-x datasets audit                                  # stored-data audit
PYTHONPATH=src python3 hpc/benchmarks/throughput.py --n 200
PYTHONPATH=src python3 hpc/benchmarks/scaling.py --n 240
```

## Claim 1 — Scientific advance

- PAZy v4.2 correctness restored and regression-tested against the
  official example/template (previously 0 experiments parsed).
- Endpoint discipline enforced end-to-end: total soluble products,
  TPA, MHET and mass loss never merged; polymer targets require polymer
  material; oligomer evidence stays identifiable.
- Evidence classes (EXPERIMENTAL/LITERATURE/COMPUTATIONAL/HYPOTHESIS/
  SYNTHETIC) separated in schema, DB, API and UI; predictions never
  become labels; missing metadata reported, never imputed.
- Validation machinery: publication/cluster/chronological splits,
  feature-group ablations A–H, conformal uncertainty, recorded search
  trials confined to training data.

## Claim 2 — Computational advance

- Artifact-based HPC execution: residue-budget length-bucketed batching,
  LPT sharding across workers, atomic + checksummed + resumable
  artifacts, sealed manifests (git/models/data/hardware/seeds).
- Runtime hardware discovery and workload resource planning; Slurm,
  local, Apptainer and Snakemake templates; CPU fallback everywhere.
- Measured here (SYNTHETIC fixture model, 2-CPU sandbox): ~267 seq/s
  single worker; 2 workers 1.95× (efficiency 0.98); 4 workers saturate
  (0.45) — see `SCALING_RESULTS.md`. GPU scaling is **not** claimed.

## Claim 3 — Research efficiency

- Transparent acquisition components plus **Pareto multi-objective**
  selection (no arbitrary weighted sum; front ranks recorded).
- Retrospective simulation with true-label reveal compares random,
  uncertainty, diversity, committee, combined and Pareto strategies
  under identical seeds; `inconclusive` is reported honestly when
  historical data are insufficient.
- Model registry makes capability legible: implemented vs gated vs
  evaluated-not-integrated, with licence status — no placeholder claims.

## Honest gaps (blockers, with owners = environment)

| Needed for full demo | Status |
|---|---|
| Real PAZy download counts + locked-test benchmark | Needs networked host (`enzyme-x datasets import-pazy-assays --download`) |
| ESMC/ESMFold2 execution + model comparison table | Needs `esm` package + GPU (+ licence re-verification) |
| GPU scaling numbers | Needs GPU/Slurm hardware |
| Foldseek/MMseqs2 descriptors | Needs those binaries |
| Design/MD tracks | Feasibility-gated (`docs/science/DESIGN_MD_FEASIBILITY.md`) |

Dashboard: the **Models & HPC** tab renders the registry probes,
discovered hardware, resource plan, execution provenance and dataset
audit live from the API (`/api/v1/models/registry`, `/hpc/hardware`,
`/hpc/plan`, `/datasets/audit`) — unavailable capabilities display as
unavailable, never as zeroes or successes.
