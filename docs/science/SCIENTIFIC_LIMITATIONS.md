# Scientific Limitations (Sprint 2/3 foundation models)

Companion to LIMITATIONS.md (project-wide) and SCIENTIFIC_VALIDATION.md.
This page records limitations specific to the Sprint 2/3 model zoo —
claims Enzyme-X must not make, and caveats that must travel with every
foundation-model output.

## Evidence discipline

- Five evidence classes are kept apart everywhere (registry cards,
  provenance, profiles, reports): **experimental**, **literature claim**,
  **computational prediction**, **generated hypothesis**, **synthetic test
  data**. No code path re-labels one as another.
- Predictions are never training labels. In particular, ESM3 generations
  (`generated_hypothesis`) and Boltz/Chai affinity outputs
  (`computational_prediction`) must not enter regression training sets.
- Missing data is reported as missing: absent embeddings, absent blocks,
  unresolved structure regions, unavailable tools — never imputed, never
  treated as negative evidence.

## Interpretation limits

- **Similarity ≠ function.** Foldseek/MMseqs hits motivate hypotheses;
  homologs differ in activity and substrate scope routinely.
- **Confidence ≠ quality of science.** pLDDT/pTM/ipTM/ranking/aggregate
  scores are engine-specific confidence/calibration quantities. They are
  not comparable across engines or structural classes, are not
  experimental B-factors/resolutions, and say nothing about catalytic
  efficiency.
- **Binding ≠ degradation.** A predicted soluble-oligomer pose (or even a
  measured oligomer affinity) does not evidence PET polymer degradation,
  which additionally depends on polymer morphology/crystallinity, surface
  accessibility and conditions (Sprint 1 feature schema).
- **Geometry ≠ mechanism.** Catalytic residues are not inferred from
  structure/descriptors alone; that requires experimental mutagenesis/
  kinetics. Structural features are descriptive statistics with methods,
  not functional annotations.
- **Embeddings ≠ understanding.** Representation quality for PETase
  activity is an empirical question (REPRESENTATION_BENCHMARKS.md);
  upstream benchmark claims do not transfer automatically to this target,
  and checkpoint/layer/pooling choices are part of cache identity
  precisely so results can't be silently swapped.

## Access & reproducibility limits

- Several headline models are gated by environment (GPU, ~26 GB
  checkpoints, ~1 TB AF3 databases) or licence (AF3 parameters, hosted
  ESM3). Enzyme-X's honest state is therefore "interface-complete,
  inference-unverified" for those engines (MODEL_AVAILABILITY.md).
- Hosted/provider endpoints change without notice; BioNeMo/Biohub hosted
  availability is deployment-specific and never asserted by probes beyond
  local configuration presence.
- Determinism is bounded by seeds + pinned revisions + recorded software
  versions; GPU nondeterminism across hardware/driver stacks is possible
  and is why executions persist environment fingerprints.

## Data limits inherited from Sprint 1

All of the above sits on an experimental corpus that is currently empty in
this deployment (gates unmet). Foundation models do not relax those gates:
they enrich features for eligible data; they do not create labels.
