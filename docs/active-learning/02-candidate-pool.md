# Active Learning — Candidate Pool

`build_candidate_pool(session, target_key=...)` selects stored proteins that
lack a measurement for the chosen Phase 3 target. Target mapping uses the
Phase 3 endpoint mapper (`map_endpoint`), so e.g. `tpa_release` excludes
proteins already measured for TPA endpoints.

Each candidate record carries:

- `protein_id`, accession, name, family, sequence presence/length;
- `experiment_count` and per-target measured flags;
- `reasons`: why the protein is in the pool (`no_experiments`,
  `missing_target_measurement`, `no_sequence`, …);
- related knowledge-gap references when Phase 4 gaps mention the protein;
- sequence cluster id (leader clustering over k-mer Jaccard distance) and
  family experiment counts for scarcity/diversity scoring.

Filters: `enzyme_family`, `has_sequence`. Proteins already measured for the
target are excluded by construction — the pool cannot recommend re-measuring
what is already known for that endpoint.
