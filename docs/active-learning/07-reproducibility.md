# Active Learning — Reproducibility

- Candidate pools derive only from stored rows; scoring uses fixed weights
  and deterministic tie-breaking (protein id).
- Each `AcquisitionRun` stores target, strategy, batch size, weights,
  candidate/selected counts and a SHA-256 `result_checksum` over the ranked
  selection. Re-running with the same pool/config reproduces the checksum
  (asserted in tests).
- Clustering (leader algorithm over k-mer sets) and MMR selection are
  order-deterministic: inputs are sorted before greedy passes.
- Simulation seeds are explicit (`seed` parameter, default fixed), so
  strategy comparisons are repeatable.

If the underlying data changed (new experiments/imports), a new run gets a
new checksum — that is the intended audit trail, not nondeterminism.
