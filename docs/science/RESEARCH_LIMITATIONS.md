# Research Limitations (Sprint 6)

Companion to docs/science/LIMITATIONS.md and docs/ml/SCIENTIFIC_LIMITATIONS.md.

## Data limits (dominant)

- The eligible experimental corpus in this deployment is still empty:
  every Sprint 6 scientific-evaluation path (retrospective AL benchmark,
  plateau analysis on real iterations, iteration comparisons of real
  research) currently runs only on synthetic plumbing fixtures.
- Retrospective AL results on the 24-protein fixture show all strategies
  within noise of random — expected at that scale; no ranking claimed.

## Method limits

- Simulator models are k-mer RandomForests over raw sequences; they
  measure *acquisition machinery*, not the production embedding models.
  Strategy rankings may differ under ESM-class features.
- EI assumes Gaussian predictions; sigma proxies (conformal half-width,
  forest spread) are approximations documented at the call sites.
- Plateau detection uses <2% relative-span heuristics over recorded
  indicators — a planning signal, not a statistical test.
- Cost units are relative planning quantities, not measured compute;
  measured costs live in HPC job records and budget consumption.

## System limits

- Literature retrieval is Europe PMC only (additional legit sources are
  future work; network-restricted environments report unavailability).
- LLM providers are optional and config-gated; deterministic fallbacks
  cover all agent roles. No paid API is required by tests or CI.
- Multi-node HPC execution of research workloads remains unverified
  (Sprint 4 status); local scheduler path is the verified reference.

## What retires these limits

A bulk-loaded eligible corpus (Sprint 1 gates met), then: real
retrospective benchmarks (incl. publication/chronological partitions),
embedding-feature simulator arms, and iteration comparisons over real
research programmes — each reported with baselines and seed variance.
