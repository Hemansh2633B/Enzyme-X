# Structure Benchmarks — protocol and current status

**Status: protocol ready, no comparative results exist yet.** No GPU and
no structure-prediction stacks are provisioned in the development sandbox,
so no engine has produced a real coordinate here. This document fixes the
evaluation design so future numbers are comparable and honest.

## Protocol

1. **Reference set**: proteins with experimental structures (RCSB PDB) at
   stated resolution, spanning the size/cofactor range of interest;
   experimental structures remain the ground truth — predictions are
   compared against them, never the reverse.
2. **Engines under identical conditions**: same input sequences (and, in a
   separate arm, same MSAs), fixed seeds recorded per run;
   OpenFold3, ESMFold2-Fast, ESMFold2 (MSA), Boltz-2, Chai-1. AlphaFold 3
   joins only where an operator legitimately holds parameters.
3. **Metrics** (computed with Biopython/TM-align-class tooling — none
   bundled yet; add as tool cards when provisioned):
   - backbone RMSD and TM-score vs reference (best chain, explicit mapping);
   - coverage/identical-coverage from Enzyme-X's own analysis;
   - confidence calibration: pLDDT/ranking-score vs empirical accuracy
     (binned), per engine namespace — never pooled across engines;
   - runtime/VRAM per target (wall-clock + device), labelled as
     environment-specific.
4. **Interaction arm** (separate): for soluble-ligand cases with measured
   affinities, pose sanity (clash fractions) and affinity-head correlation
   reported *as computational-vs-measured agreement*, with the standing
   caveat that predicted binding ≠ polymer degradation.
5. **Reporting**: per-target table (engine, seed, checkpoint revision,
   metrics, failures) — failures are results too and are never dropped.
   No aggregate "winner" without per-target disclosure and uncertainty.

## What Enzyme-X already provides for this

- Uniform registration (`source`, checkpoint version, seeds, cache key,
  confidence metadata) across OpenFold3/ESMFold2/AF3/Boltz-2/Chai-1;
- `structures analyze` (coverage/confidence/low-confidence regions) and
  `structures features` (versioned descriptors) over any engine's output;
- Foldseek structural search for reference-neighbourhood context
  (similarity ≠ functional equivalence).

## Current honest result (2026-12-27)

Zero real predictions. All engine paths are verified against fakes
implementing the documented upstream I/O. The first benchmark run requires
a GPU host with the relevant isolated environments (MODEL_INSTALLATION.md)
and a curated reference set; its report should be filed as
`docs/science/STRUCTURE_BENCHMARK_RESULTS.md` superseding this protocol
note — with numbers only then.
