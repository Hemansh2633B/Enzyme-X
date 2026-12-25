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

- `cli/main.py --help` startup ≈ 0.5 s on the audit machine (Typer +
  SQLAlchemy import floor; pandas is now lazy-loaded only by the export
  command that needs it).
- Graph statistics still build the NetworkX graph in memory per call
  (column-pruned load; ~57 ms at ~2.8k nodes / ~5.3k edges) — cache at
  the proxy for hot dashboards, or move to union-find if graphs reach
  ~100k edges.
- Subgraph queries are SQL-bounded BFS (~24 ms at depth 2 on the demo
  graph); depth 4 on dense graphs is the expensive corner by design.

Measured numbers and reproduction command: `performance-baseline.md`.
Resource guidance: 4 GB RAM runs the full local profile (demo + API +
dashboard) comfortably; ESM-2 650M inference wants ≈4 GB free RAM on CPU
(float32) — use `protein` extra only when embedding.
