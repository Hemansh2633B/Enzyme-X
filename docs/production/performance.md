# Performance Engineering Notes

Principles (Phase 7, §14): profile before optimising; keep the CPU-only
local profile light; never load PLMs or whole tables for navigation.

## What is already engineered

- **Lazy PLM loading:** ESM-2 weights load only when embeddings are
  requested; cached by model+sequence-hash+dimension; basic browsing never
  touches torch.
- **Bounded queries everywhere:** pagination on list endpoints; graph
  traversal depth ≤ 4 / ≤ 500 nodes; dashboard never bulk-loads the DB.
- **Incremental graph sync:** unchanged rows are not rewritten.
- **Artifact format:** embeddings stored as raw numeric `.npy`
  (`allow_pickle=False`); model artifacts single-file pickles with
  SHA-256 registry checksums.
- **Rate/size limits** on the API protect shared deployments from
  accidental or abusive expensive calls.

## Known hot spots (documented, not hidden)

- `cli/main.py --help` startup ≈ 1.1 s on the Phase 7 baseline machine
  (Typer app-graph construction); acceptable for a CLI, noticeable in loops.
- Dashboard statistics aggregate in Python (`session.query(...).all()`);
  fine at current scales (10^2–10^4 proteins), worth SQL aggregation if
  corpora grow 100×.
- Graph analytics load the projection in memory (NetworkX) per call —
  bounded by the stored graph size; cache at the proxy for hot dashboards.

Measured numbers and reproduction command: `performance-baseline.md`.
Resource guidance: 4 GB RAM runs the full local profile (demo + API +
dashboard) comfortably; ESM-2 650M inference wants ≈4 GB free RAM on CPU
(float32) — use `protein` extra only when embedding.
