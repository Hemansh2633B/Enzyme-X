# Model Comparison

> Sprint 2/3 supersedes the capability framing here: see
> FOUNDATION_MODEL_COMPARISON.md (representations) and
> STRUCTURE_MODEL_COMPARISON.md (structure). This page's environment
> measurement table below remains accurate and is retained.

## Measured in this environment

| Model | Executed? | Evidence |
|---|---|---|
| fixture-test | Yes (unit tests, HPC benchmarks, e2e demo) | SYNTHETIC plumbing numbers in `docs/hpc/SCALING_RESULTS.md` |
| ESM-2 / ProtT5 / SaProt | No (no torch/weights/GPU) | Adapter code + mock-based tests only; unit tests skip cleanly |
| ESMC-300M/600M/6B | No (`esm` package/GPU absent) | Card + gated adapter; `verified_here=false` |
| OpenFold3 / Boltz-2 | No (binaries absent) | Existing runners fail honestly with install guidance |

**No representation-quality or downstream-performance comparison can be
claimed yet.** Any table of real-model metrics would be fabricated in this
environment, so this document records the protocol instead.

## Comparison protocol (execute on GPU host, then fill this table)

For each candidate representation (ESM-2 650M baseline, ProtT5, SaProt,
ESMC-300M, ESMC-600M; ESM3/AMPLIFY only if gated items resolve):

1. Same dataset version + eligibility (Phase 2 audit) and same
   publication/cluster-aware splits.
2. Same feature-group ablations (A–H) and same regressor suite.
3. Report per target (pet_mass_loss / tpa_release / mhet_release):
   MAE, RMSE, R², Spearman, bias, conformal coverage, per-cluster metrics,
   with seed variance.
4. Report systems metrics: embedding dim, context limit, GPU memory,
   seq/s + residues/s at fixed batch budgets, artifact storage/sequence.
5. Generalisation: leave-one-cluster-out / chronological split results —
   never random-split-only claims on small data.
6. Promotion requires documented independent validation; a better
   training score never promotes a model automatically.

Embedding spaces are never concatenated across checkpoints without an
explicit trained projection (recorded as its own feature configuration).
