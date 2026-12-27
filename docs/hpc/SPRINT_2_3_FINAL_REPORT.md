# Sprint 2+3 Final Report — Foundation Models, Structural Intelligence, Multimodal Profiles

Date: 2026-12-27 · Branch: `arena/0f21706d-enzyme-x` · Base: `fff86e5` (main) ·
Sprint 1 merged as PR #17 (`4c40f64`).

This report implements Sprint 2 (Phase 2A model-zoo foundations, 2G
time-series reconciliation, Phase H alignment, Phase I prediction-engine
refinement) and Sprint 3 (Phase J feature ablation, Phase K CLI/API) as
scoped in the Sprint 2/3 plan, **without changing any locked scientific
decision from prior sprints**. Where the sandbox could not produce real
evidence (no GPU, no torch/`esm` packages, no HPC binaries, Hugging Face
and pazy.eu unreachable, empty experimental corpus), the report says so
explicitly instead of implying results.

## Headline honesty statement

- **Nothing in Sprint 2/3 is Real-inference-tested or
  Scientifically-benchmarked.** Everything new is Unit-tested and/or
  Integration-tested against faithful fakes of the documented upstream
  APIs (fake `esm` modules, fake CLI binaries, injected transports).
- The experimental corpus in this deployment is still empty: all three
  targets remain `not_eligible` under Sprint 1 gates (never relaxed).
  The Phase J ablation harness therefore produces blocker reports, not
  scores — by design.
- No weights were downloaded by any code path or test. No licence-gated
  artefact (AlphaFold 3 parameters, hosted ESM3) is fetched, bundled or
  redistributed.
- Licences were verified from upstream sources on 2026-12-27
  (MODEL_LICENSING_REGISTER.md): Biohub/esm MIT (LICENSE.md read verbatim);
  ESMC `biohub/*` checkpoints MIT; ESMFold2/-Fast MIT; chai-lab Apache-2.0;
  Boltz MIT; AlphaFold 3 code Apache-2.0 with **separately restricted,
  request-gated parameter terms**; Foldseek/DSSP GPL-3.0 (subprocess only).

## Phase 2A — Model zoo foundations

- **Typed registry** (`model_zoo/registry.py`): `ModelCard` with separate
  code/weights licences, task, access mode, adapter hint, pip extra,
  install hint, resource estimate, input/output modes, batching/seed/auth
  flags. `probe_model`/`probe_all_models` are download-free and report
  dependency presence + provider configuration (booleans only). `models
  list|show|probe|install-info` CLI and `GET /models/{key}` API expose it.
  AlphaFold 3 probes require operator env configuration — no false ready.
- **Content-addressed storage** (`model_zoo/storage/cache.py`): embedding
  keys bind sequence SHA-256 + model/tokenizer revision + layer + pooling +
  windowing + precision; structure keys additionally bind generation
  settings, MSA/template/input checksums and seeds; atomic writes refuse
  differing bytes at an existing path. Revisions can never be silently mixed.
- **Provenance builder** (`model_zoo/provenance.py`): model id/revision,
  checkpoint checksum, software versions, hardware, full config, timestamps,
  warnings, evidence class (`computational_prediction` /
  `generated_hypothesis` — never experimental).

## ESMC (Phase 2A)

`model_zoo/embeddings/esmc.py`: Biohub HF path (`EsmcForMaskedLM` +
`EsmcTokenizer`, `output_hidden_states`) primary, legacy SDK path fallback.
Lazy load; device auto/explicit; layer selection; mean/max pooling;
overlapping windows (capacity 2046 residues) with residue-mean
reconstruction — never truncate; padded batching with per-sequence
fallback; BOS/EOS stripped (`hidden[1:1+len]`). Unit-tested with a fake
module implementing the documented API (batching, windowing, layers,
error surfacing). 300M/600M/6B cards; `esmc-300m` is the CPU-feasible tier.

## ESM3 (Phase 2A) — MIT-only boundary

`model_zoo/design/esm3.py`: embeddings via
`forward_and_sample(SamplingConfig(return_per_residue_embeddings=True))`,
generation via `generate(GenerationConfig(track=..., num_steps=...))`.
Only `esm3-open` (MIT) is integrated. Hosted ESM3 (non-commercial, API
key) is deliberately excluded; legacy `esm3-sm-open` stays
`evaluated-not-integrated`. Generated outputs are typed
`evidence_class="generated_hypothesis"` and can never become labels.

## Batched embedding engine (Phase 2A/H)

`protein_intelligence/embeddings/batch.py` + service `generate_embeddings_batch`:
length-bucketed adapter batches with per-item fallback, per-record error
isolation, order preservation; SaProt keeps its per-protein-token_config
sequential path; identical sequences in one batch reuse the just-persisted
row (collision-safe). `config.py` gained model ids/revisions and tool paths.

## Structure prediction (Phase H)

- **ESMFold2/ESMFold2-Fast** in-process adapters (Biohub `esm`): verified
  `EsmFold2Model` + `ESMFold2InputBuilder().fold(...)` flow; entities for
  protein/DNA/RNA/ligands/modifications; Fast rejects MSA requests loudly.
- **AlphaFold 3** external-process adapter against an operator checkout
  (`run_alphafold.py`, documented JSON I/O: `modelSeeds`, entity lists,
  ranking CSV, summary confidences). Parameters are never fetched.
- **OpenFold3** (pre-existing runner): seeds → `modelSeeds`, confidence
  sidecars harvested into `confidence_metadata`.
- All engines: fixed argv (no shell), persisted execution rows, distinct
  `predicted` registrations with engine/checkpoint provenance; confidence
  namespaces kept engine-specific.

## Interactions (Phase H) — Boltz-2 + Chai-1

`interactions predict --engine boltz2|chai1`. Chai-1 via documented
`chai-lab fold` CLI (Apache-2.0, CUDA GPU); top candidate registered with
all `aggregates_scores.json` stored verbatim; affinity recorded `null`
(Chai-1 has no affinity head — never invented). Boltz-2 affinity head
retained verbatim. Both register `interaction_hypotheses` with
`evidence_class=computational_prediction`; docs enforce
binding ≠ degradation ≠ affinity-measurement discipline.

## Providers (Phase 2A)

`model_zoo/providers/bionemo.py`: BioNeMo NIM provider over an injectable
transport; endpoint/key-name from settings/env; key read at call time,
never stored/logged/recorded. Wire defaults are deployment-configurable
and labelled unverified (no official docs reachable in-sandbox).

## Structural intelligence (Phase H/I)

- `structures/tools.py`: subprocess runners + parsers for Foldseek, DSSP,
  FreeSASA, HMMER (hmmscan), InterProScan; honest `ModelNotInstalledError`
  when binaries absent; `tool_availability()` via API `/tools/status`.
- `structures/features.py` + service `extract_structural_features`:
  versioned `structural-features-v1:<source>:<checksum>` sets;
  experimental (RCSB) vs predicted (engine/pLDDT) namespaces never blended;
  coverage/missing regions explicit, never imputed; DSSP/FreeSASA layers
  degrade to warnings with no fabricated values.
- `structures/search.py`: Foldseek structural search + MMseqs2 sequence
  search with non-equivalence notes (similarity ≠ function).

## Multimodal profiles (Phase I)

`consolidation/multimodal.py`: grouped profiles (sequence descriptors,
per-model embedding spaces, structural features, interaction hypotheses,
experimental annotations) with per-group evidence classes and manifest;
`fuse_groups` supports `separate` and auditable `concat_with_manifest`
(row-count and strategy mismatches raise). `get_profile` extended
additively; `intelligence multimodal` CLI + API.

## Phase J — Feature ablation / representation benchmark

`scripts/multimodal_ablation.py`: per target, versioned dataset →
`assemble_matrix` blocks → per-block and manifest-fused evaluation under
**identical** sequence-cluster GroupKFold splits (dummy/Ridge/RF);
unavailable blocks reported with reasons; synthetic data flagged.
Executed on this deployment: all targets `not_eligible` (Sprint 1 gates
intact). Protocols: docs/science/REPRESENTATION_BENCHMARKS.md,
STRUCTURE_BENCHMARKS.md, FEATURE_ABLATION.md.

## Phase K — CLI/API completion

- CLI: `models list|show|probe|install-info`; `structures predict
  --engine openfold3|esmfold2|esmfold2-fast|alphafold3 --seeds/--device/
  --model-id/--num-loops/--num-sampling-steps`; `structures features`;
  `structures foldseek`; `interactions predict --engine`; `intelligence
  multimodal`. Unknown models/engines exit 1 with guidance.
- API: `GET /models/{key}`, `GET /tools/status`,
  `GET /proteins/{id}/multimodal`, `POST /proteins/{id}/structures/features`.
  Structure prediction stays CLI/HPC-only (never blocking HTTP).
- Fixed `--revision` override key bug (`model_revision` → `revision`).

## Tests & verification

| Suite | Result |
|---|---|
| `test_sprint23_foundation_models.py` (registry/probes, ESMC/ESM3/ESMFold2/Chai/AF3 fakes, batch engine, BioNeMo, cache keys, ablation) | 28 passed |
| `test_sprint23_services.py` (service batch, structural features, runners, CLI, API) | 14 passed |
| Full unit | 350 passed, 9 skipped (torch/transformers/catboost/xgboost absent) |
| Integration | 54 passed, 1 skipped (network opt-in) |

Lint/type/security gates (ruff, mypy, bandit) run in CI on the PR.

## What remains blocked (explicit)

1. **Real inference** for ESMC/ESMFold2/ESM3/Chai-1/Boltz-2/openfold3:
   needs isolated envs (`esm`/`chai` extras added; deliberately outside
   `all`/`full`) + GPU hosts + weight downloads from a networked host.
2. **AlphaFold 3**: operator-held parameters + ~1 TB databases; never
   bundled by design.
3. **External binaries** (Foldseek/DSSP/FreeSASA/HMMER/InterProScan):
   provision + point env vars; parsers already tested via fakes.
4. **Benchmarks**: need the PAZy corpus bulk-loaded (networked host) so
   Sprint 1 gates can pass, then GPU embedding generation + structure
   runs under the documented protocols.
5. **BioNeMo**: needs a real deployment; wire format to confirm against
   the deployment's OpenAPI document.

## Documentation added (Part O)

`docs/models/`: MODEL_REGISTRY (generated from live registry),
MODEL_LICENSING_REGISTER, MODEL_AVAILABILITY (per-component status),
FOUNDATION_MODEL_COMPARISON, STRUCTURE_MODEL_COMPARISON,
MODEL_INSTALLATION. `docs/protein-intelligence/`: FOUNDATION_MODEL_ARCHITECTURE,
ESMC_INTEGRATION, ESM3_INTEGRATION, STRUCTURE_PREDICTION,
STRUCTURAL_FEATURES, INTERACTION_MODELLING, MULTIMODAL_PROTEIN_PROFILES
(+cli.md/api.md extensions). `docs/science/`: REPRESENTATION_BENCHMARKS,
STRUCTURE_BENCHMARKS, FEATURE_ABLATION, SCIENTIFIC_LIMITATIONS.
`docs/hpc/`: MODEL_RESOURCE_REQUIREMENTS, GPU_INFERENCE_GUIDE,
BENCHMARK_REPORT (sandbox measurements only), this report.
CHANGELOG + IMPLEMENTATION_STATUS updated.
