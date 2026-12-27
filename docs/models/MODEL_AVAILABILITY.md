# Model Availability — per-component honest status

Status taxonomy (never combined into a single vague grade):

`Planned` → `Implemented` → `Import-tested` → `Unit-tested` →
`Integration-tested` → `Real-inference-tested` → `Scientifically-benchmarked`

Assessment date: 2026-12-27. Development environment constraints: no GPU,
no torch/transformers/esm/chai_lab packages, no HPC binaries
(Foldseek/DSSP/FreeSASA/HMMER), Hugging Face unreachable, 2 CPUs / 4 GiB RAM.
Consequently **nothing in Sprint 2/3 is Real-inference-tested or
Scientifically-benchmarked** — claiming otherwise would be fabrication.
"Unit-tested" here means exercised against faithful fakes of the upstream
APIs (fake `esm` modules implementing the documented Biohub entry points,
fake CLI executables implementing documented output layouts, injected
HTTP transports). "Integration-tested" means driven through the real
service/DB/CLI/API stack with those fakes.

| Component | Status | Evidence / blocker |
|---|---|---|
| Model registry + typed cards + probes | Unit-tested | `test_sprint23_foundation_models.py`, `test_model_zoo.py`; live probe via CLI/API |
| ESM-2 adapters (pre-existing) | Integration-tested (pre-existing) | Phase 2 tests; torch-gated skips here |
| ProtT5 / SaProt adapters (pre-existing) | Integration-tested (pre-existing) | Phase 7 tests with numpy fakes |
| ESMC adapter (300M/600M/6B) | Unit-tested | Fake Biohub `EsmcForMaskedLM`/`EsmcTokenizer`: pooling, layer selection, windowing, padded batching. Blocker for real inference: `esm` package + weights download (HF unreachable) + GPU for 600M/6B |
| ESM3-open adapter | Unit-tested | Fake SDK (`encode`→`forward_and_sample(return_per_residue_embeddings=True)`, `generate`). Larger ESM3 variants: hosted-only, excluded by licence |
| Batched embedding engine + service batch path | Integration-tested | Fixture model through DB; same-batch identical-sequence reuse; isolation + order tests |
| OpenFold3 runner (pre-existing, +seeds/confidence) | Integration-tested | Fake `run_openfold`; seeds recorded in execution config |
| ESMFold2 / ESMFold2-Fast adapters + runner | Unit-tested (adapter), Integration-tested wiring via fake module | Fake `EsmFold2Model`/`ESMFold2InputBuilder`. Blocker: `esm` package + ~26 GB checkpoint + GPU |
| AlphaFold 3 adapter + runner | Unit-tested | Fake official checkout (`run_alphafold.py` emitting documented outputs). Blocker: operator-held parameters (request-gated), genetic DBs (~1 TB), CC≥8.0 GPU |
| Boltz-2 runner (pre-existing) | Integration-tested | Fake `boltz` binary (Phase 7 tests) |
| Chai-1 adapter + runner | Integration-tested | Fake `chai-lab fold` CLI through service/DB |
| BioNeMo provider (ESM2, ESM1nv NIMs) | Unit-tested | Injected transport; env-auth, error surfacing, no-secret logging. Blocker: operator deployment + credentials |
| MMseqs2 (clustering pre-existing; search new) | Integration-tested (clustering, pre-existing); search Unit-tested parser | Binary absent here |
| Foldseek search | Unit-tested | Parser + fake-binary runner path (search via service-resolved files) |
| DSSP / FreeSASA layers | Unit-tested | Fake binaries end-to-end; absence → recorded warnings, no fabricated values |
| HMMER hmmscan / InterProScan | Unit-tested (parsers) | tblout/TSV parsers; runners gated on binaries (+Pfam DB for hmmscan) |
| Structural feature engine | Integration-tested | Synthetic PDB (predicted + experimental) through service→DB→profile/API/CLI |
| Multimodal profiles + fusion manifest | Integration-tested | Group preservation, concat-with-manifest, mismatch rejection |
| Sequence/structural search service paths | Unit-tested (parsers/runners) | Binaries absent; CLI/service plumbing covered by fakes where feasible |
| Representation benchmark harness | Unit-tested | Pure ablation functions; identical-split guarantees pinned |
| Feature ablation on real corpus | Executed — blocked by data | `scripts/multimodal_ablation.py` on empty DB: all targets `not_eligible` (Sprint 1 gates intact). No scores exist to report |
| Structure benchmark on real targets | Planned (protocol documented) | Needs GPU + local tools; protocol in STRUCTURE_BENCHMARKS.md |
| RFdiffusion / RFD4-Proteina / ProteinMPNN / LigandMPNN / MD | Evaluated-not-integrated | Research tracks only; see registry notes |

## What "ready" means in probes

`enzyme-x models probe` reports per-model: dependency presence
(imports/executables), provider configuration presence (booleans only),
and a combined `ready` flag. `ready=no` for gated models in an
unprovisioned environment is the honest default, not a defect — the
install guide lists exactly what flips each one.

## Path to Real-inference-tested

For each gated component: provision the isolated environment from
MODEL_INSTALLATION.md, run `models probe` until `ready=yes`, run a smoke
inference on a short public sequence, record the execution (the service
already persists provenance incl. software versions, device, seeds), then
update this table with the date/hardware/checkpoint revision. Only after
that may a component advance — and scientific benchmarking additionally
requires eligible experimental data (Sprint 1 gates), which does not yet
exist in this deployment.
