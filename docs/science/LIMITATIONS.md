# Scientific Limitations (standing section for all reports)

1. **Predictions are not measurements.** Computational outputs (embeddings,
   predicted structures, Boltz-2 affinities, regression scores, acquisition
   ranks) are HYPOTHESIS/COMPUTATIONAL class and must never be presented as
   experimentally demonstrated PET degradation.
2. **Endpoint non-interchangeability.** PET polymer mass loss, TPA release,
   MHET release and total soluble products are different endpoints; oligomer/
   monomer/model-substrate evidence does not establish polymer degradation.
3. **Binding ≠ catalysis ≠ polymer degradation.** Docking/complex prediction
   on soluble analogues does not demonstrate activity on a PET surface.
4. **Structure confidence ≠ catalytic confidence.** pLDDT/PAE/pTM/ipTM
   describe model confidence in coordinates, not function. Similar fold ≠
   same specificity.
5. **Sparse, heterogeneous metadata.** PAZy conditions/properties are often
   missing. Missing is reported as missing; cross-study comparability is
   limited by protocol differences (film vs powder, crystallinity, dose,
   duration). Digitised values carry extra uncertainty (flagged in-schema).
6. **Small-data risk.** Eligible polymer observations per target may be few;
   cluster/publication-aware validation and honest `inconclusive` outcomes
   take precedence over impressive-looking random-split scores.
7. **Model-specific caveats.** ESMC adapter unverified in this environment;
   weight licences for several new models are conflicting/unverified
   (register doc) and gate any use. SaProt needs experimental/computed
   structure tokens — token provenance bounds its claims.
8. **Benchmarks here are synthetic.** Fixture-model throughput/scaling and
   the end-to-end demo validate plumbing only; no biological or GPU
   performance claim follows from them.
9. **Real-data baseline pending.** Polymer observation/protein/publication
   counts require a networked PAZy download (Phase 2 blocker); until then
   dataset-size-dependent claims must not be made.
10. **Design/MD not validated.** No de novo design or MD result exists in
    this project; substrate parametrisation for PET oligomers is an open
    prerequisite, not an implementation detail.
