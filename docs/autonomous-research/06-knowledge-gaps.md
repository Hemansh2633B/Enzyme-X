# Knowledge gaps

`research/gaps.py::detect_gaps` applies fixed deterministic rules:

- **Protein**: missing sequence; unresolved identity; no experiments; missing
  descriptors/embeddings; empty protein index.
- **Experimental data**: numeric values without units; without assay
  conditions (temperature/pH/duration); non-numeric/censored values.
- **Literature**: measurements without linked publications; Phase 1 evidence
  claims still pending review.
- **Machine learning**: latest Phase 3 dataset not `ready` (with gate
  reasons); ready dataset without a champion; champion OOF Spearman < 0.3.

Each gap has a stable `gap_key`, category, priority + score, rationale and
supporting record references. `persist_gaps` upserts by `(session_id,
gap_key)`, refreshes `last_seen_iteration`, and auto-resolves open gaps the
rules no longer fire on (with resolution evidence). Scores are rule-assigned
constants — LLMs never re-rank them.
