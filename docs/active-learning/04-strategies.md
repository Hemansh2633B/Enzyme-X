# Active Learning — Strategies

`rank_candidates` implements six strategies over the scored pool:

- `uncertainty` — pure calibrated-uncertainty sampling;
- `committee` — query-by-committee (disagreement only);
- `diversity` — greedy max-min sequence distance (no near-duplicates);
- `cluster` — scarcity-first ordering (cluster spread handled by MMR);
- `gap_driven` — knowledge-gap relevance first;
- `combined` — weighted score with an MMR-style diversity penalty
  (λ = 0.15 per unit similarity to already-selected sequences).

All strategies are deterministic: identical pool + config ⇒ identical batch
and identical `result_checksum` on the persisted run. Batch selection never
contains duplicate proteins. `batch_size` is capped by pool size.
