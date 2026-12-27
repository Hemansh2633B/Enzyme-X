# Kaggle 2×T4 Manual Testing Guide

Purpose: run Enzyme-X end-to-end on real hardware (Kaggle **GPU T4 x2**)
to close the "implemented + fake-tested, never GPU/data-verified" gaps
from Sprints 2–6. Companion artifacts: `notebooks/kaggle_enzyme_x_t4.ipynb`
(same flow as cells) and `scripts/kaggle_t4_run.py` (staged driver,
stages 0–6). Estimated time: 20 min setup · 5–15 min embeddings (corpus
dependent) · minutes for training/benchmarks.

## Ground rules (read first)

1. **Never relax eligibility gates, splits, or schemas to force a
   result.** `not_eligible` / `inconclusive` are valid findings — record
   the reasons verbatim; they are the data-quality evidence.
2. Always use the **`enzyme-x` console script** (after pip install).
   `python -m enzyme_x.cli.main` has a known pre-existing quirk and
   silently drops later commands.
3. Keep everything under `/kaggle/working` (DB, data, HF cache) so a
   runtime restart doesn't lose work; zip results at the end.
4. Predictions are computational — never write them back as labels.

## Step 0 — Kaggle kernel settings

- Settings → **Accelerator: GPU T4 x2** (restart runtime after changing).
- Settings → **Internet: ON**.
- Verify: first notebook cell `!nvidia-smi` shows 2× Tesla T4 (15 GiB each).

## Step 1 — Install (reuse Kaggle's torch; don't download a second one)

```bash
git clone --depth 1 https://github.com/Hemansh2633B/Enzyme-X.git
cd Enzyme-X
pip install -e . --no-deps
pip install "pydantic>=2" "pydantic-settings>=2" sqlalchemy alembic fastapi \
  typer rich httpx biopython networkx pyyaml pandas scipy python-dateutil \
  scikit-learn matplotlib optuna
which enzyme-x   # must print a path
```

Why `--no-deps`: Kaggle images ship a tested torch/transformers stack;
`pip install -e .[protein]` would pull a fresh multi-GB torch and can
break CUDA compatibility. If `esm2-650m` probe later says deps missing,
add: `pip install transformers safetensors` (small).

Persistent storage env (notebook cell or `export`):

```bash
export ENZYME_X_DATA_DIR=/kaggle/working/enzyme_x_data
export ENZYME_X_DATABASE_URL=sqlite:////kaggle/working/enzyme_x_data/enzyme_x.db
export ENZYME_X_RESULTS_DIR=/kaggle/working/enzyme_x_results
export HF_HOME=/kaggle/working/hf_cache
```

## Step 2 — Environment + hardware checkpoints

```bash
python scripts/kaggle_t4_run.py --stage 0   # expect cuda_device_count: 2, two Tesla T4
python scripts/kaggle_t4_run.py --stage 1   # hpc hardware + doctor + models probe
```

Expected: `recommended_profile: multi_gpu`, GPU memory/utilisation
reported, `esm2-650m` deps ok. If Stage 0 shows 0 GPUs → wrong
accelerator setting; fix before spending session time.

## Step 3 — Data: PAZy import + audit

```bash
enzyme-x init                                # create/migrate DB schema FIRST (fresh DBs have no tables)
python scripts/kaggle_t4_run.py --stage 2    # stage 2 runs init itself, then:
# manual equivalent: enzyme-x prediction data import-pazy
#                    enzyme-x prediction audit
```

> **`no such table: experiments` / `imported_datasets`** = you skipped
> `enzyme-x init` on a fresh database. Run it, then re-run Stage 2
> (the PAZy download itself usually already succeeded; import is
> checksum-deduped, so retrying is safe).

Expected: import counts (retrieved/created/updated/skipped) + dataset
SHA-256, then per-target audit (proteins/observations/publications,
eligibility, reasons). If the download fails (network policy), fallback:
download `pazy_polymer_assays.json.gz` on your own machine → upload as
Kaggle Dataset → `enzyme-x datasets import-pazy-assays /kaggle/input/<dataset>/pazy_polymer_assays.json.gz`.

**Decision point:** if all targets stay `not_eligible`, read the reasons
(they name the exact missing counts). That is today's known sandbox
state — on a full PAZy import you should see real eligibility movement.
Record the audit JSON whatever happens; it becomes your baseline.

## Step 4 — Embeddings on GPU (first real inference)

```bash
python scripts/kaggle_t4_run.py --stage 3
# manual equivalent:
# enzyme-x sync pazy --substrate PET        # sequences+accessions (merges into assay stubs)
# enzyme-x sync uniprot --limit 2000        # fill any remaining accessioned stubs
# enzyme-x embeddings generate --all --device cuda
# enzyme-x embeddings status
```

> The PAZy **assay** import intentionally creates sequence-less protein
> stubs (assays reference proteins by PAZy id). Sequences come from the
> PAZy REST sync (same ids → merge, never duplicate). If
> `embeddings generate --all` says "provide protein ids or --all",
> sequences are still missing — run the sync lines first.

First run downloads `facebook/esm2_t33_650M_UR50D` (~2.6 GB, Apache-2.0
weights via transformers) to `$HF_HOME`. Embeddings are
content-addressed cached: interrupting and re-running only computes
missing items; per-item failures are listed, not hidden. For a bounded
smoke test, embed specific accessions instead of `--all`:
`enzyme-x embeddings generate P12345 Q67890 --device cuda`.

Optional Stage 4b (ESMC 300M/600M — needs the `esm` package, ~5 GB own
torch build; only if session time allows):
`pip install esm` in a **separate venv** per docs/models/MODEL_INSTALLATION.md,
then `enzyme-x models probe esmc-300m`. Skip AlphaFold3 (request-gated
weights) and Chai-1 initially — retrieval-first ordering (§24).

## Step 5 — Dataset build + baseline training

```bash
python scripts/kaggle_t4_run.py --stage 4 --target tpa_release
# manual:
# enzyme-x prediction data build --target tpa_release
# enzyme-x prediction train --target tpa_release \
#   --models ridge,hist_gradient_boosting,random_forest \
#   --configs E_descriptors_conditions \
#   --strategy sequence_cluster --locked-test-fraction 0.15
# enzyme-x prediction leakage-audit --target tpa_release
```

Expected: dataset version with eligibility summary; training-run table
with OOF RMSE per model (failed runs retained with reasons); leakage
audit `no_critical_leakage`. Locked test (15%) is excluded from fitting,
tuning and AD thresholds. Once embeddings exist, add:
`--configs cfg_esm2_only --models ridge,random_forest` and compare via
`enzyme-x prediction compare <run_a> <run_b>` (protocol-equivalence
checked) and `enzyme-x experiments list --target tpa_release`.

## Step 6 — Benchmarks (GPU arms finally measurable)

```bash
python scripts/kaggle_t4_run.py --stage 5 --target tpa_release
# manual:
# enzyme-x hpc benchmark --quick
# enzyme-x active-learning benchmark --target tpa_release --seeds 42,43,44
```

Expected: `hpc benchmark` GPU arm reports measured throughput on T4
(not `unavailable`); CPU scaling measured on Kaggle vCPUs. The AL
benchmark runs 9 strategies vs random on a group-disjoint independent
evaluation set — first scientifically meaningful curves **if** the
corpus is eligible; otherwise `inconclusive` with reasons (record them).
Save outputs; compare final MAE ± seed std vs random — no claim inside
noise.

## Step 7 — Report + preserve artifacts

```bash
python scripts/kaggle_t4_run.py --stage 6 --target tpa_release
enzyme-x research loop create "Kaggle T4 verification" --max-tasks 50
enzyme-x research loop report <session_id> --output-dir /kaggle/working/enzyme_x_results
cd /kaggle/working && zip -qr enzyme_x_kaggle_results.zip enzyme_x_results enzyme_x_data/enzyme_x.db
```

Download the zip from the notebook output panel (and/or save as a
Kaggle Dataset) so the next session can attach it at `/kaggle/input/`
and continue (DB + caches resume where you stopped).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `cuda_device_count: 0` | Accelerator not set to GPU T4 x2 → Settings, restart runtime |
| `enzyme-x: command not found` | `pip install -e . --no-deps` in the repo dir; check PATH |
| `python -m enzyme_x.cli.main` missing commands | Known quirk — always use the `enzyme-x` console script |
| PAZy download fails | Internet OFF, or use the manual-upload fallback (Step 3) |
| HF download stalls | Check Internet ON; HF datasets gated? ESM2-650M is public; set `HF_TOKEN` secret only if prompted |
| OOM on embeddings | Embed in smaller batches by accession list; ensure `--device cuda`; T4 16 GB fits 650M fp16 comfortably — OOM usually means fp32 + huge batch, retry defaults |
| `no such table: …` | Run `enzyme-x init` (migrates DB), then retry the stage |
| `NOT ELIGIBLE` on train | Read audit reasons (Step 3); do not edit gates — record and continue to benchmarks/report stages |
| Session dies / restarts | Storage is under `/kaggle/working`; re-run the same stage — caches/DB resume |

## What success looks like (fill in, don't embellish)

- [ ] Stage 0: 2× T4 visible, torch CUDA ok
- [ ] Stage 1: `multi_gpu` profile; probes recorded
- [ ] Stage 2: PAZy import counts + checksum; audit JSON saved
- [ ] Stage 3: embedding execution success/failed counts; cache persisted
- [ ] Stage 4: dataset version + ≥1 completed training run (or recorded not_eligible reasons); leakage audit result
- [ ] Stage 5: GPU benchmark numbers measured; AL benchmark completed or inconclusive-with-reasons
- [ ] Stage 6: `kaggle_summary.json` + results zip downloaded

Bring the filled checklist + zip back and the repo docs (REAL_DATA_BASELINE,
PERFORMANCE_BENCHMARKS, SPRINT_6_FINAL_REPORT status matrix) get updated
with *measured* numbers.
