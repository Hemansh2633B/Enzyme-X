# Interaction Modelling

Enzyme-X predicts **interaction hypotheses** — computational complex
structures and (Boltz-2 only) affinity estimates for soluble ligands.
Three biologically distinct questions are kept strictly separate:

1. **Soluble-oligomer binding** (enzyme + soluble PET oligomer analogue):
   what Boltz-2/Chai-1 model. A high-confidence pose is still a prediction,
   not a measurement, and says nothing direct about polymer degradation.
2. **Polymer degradation** (enzyme + solid PET): an experimental,
   condition-dependent process (crystallinity, morphology, Mw…). No
   structure predictor evidences it; only experimental assays do.
3. **Protein–protein interactions**: complex prediction with a partner
   sequence; again a hypothesis about geometry, not measured affinity.

## Engines

### Boltz-2 (default, pre-existing runner)
`protein_intelligence/interactions.predict_interaction` builds the Boltz
YAML (protein ± ligand SMILES with `affinity` property, or protein +
partner), runs `boltz predict` (fixed argv), registers the complex as a
predicted structure (`source="boltz2"`) and stores confidence
(`confidence_score`, `ptm`, `iptm`, `ligand_iptm`) and affinity
(`affinity_pred_value` = log10 IC50 µM, `affinity_probability_binary`)
verbatim in provenance. MIT code + weights.

### Chai-1 (new, gated)
`model_zoo/interaction/chai1.Chai1Adapter` drives the documented
`chai-lab fold input.fasta output` CLI (Linux, CUDA/bf16 GPU; Apache-2.0).
Inputs: protein chains, partner protein, ligand SMILES (CCD codes need
upstream's Python API and are rejected by the CLI adapter with guidance),
DNA/RNA. Outputs: candidate CIFs (five samples by default; top-ranked
`pred.model_idx_0.cif` registered, all candidates recorded) plus
`aggregates_scores.json` stored verbatim. Chai-1 has no Boltz-style
affinity head — `affinity` is recorded as `null`, never invented.
Optional `--use-msa-server` mirrors Boltz's network MSA mode (off by
default; shared-resource etiquette applies upstream).

```bash
enzyme-x interactions predict <id> --smiles CCO --engine boltz2
enzyme-x interactions predict <id> --smiles CCO --engine chai1
enzyme-x interactions predict <id> --partner-protein <id2> --engine chai1
```

## Provenance & registration

Each run writes a `ModelExecution` (model_name = engine, full config:
sequences' accessions/lengths, ligand SMILES or partner accession, MSA
mode, executable, timeout) and registers the complex structure with
`experimental_metadata` carrying ligand/partner/scores and
`confidence_metadata` for downstream features. Hypotheses surface in
profiles under `interaction_hypotheses` with
`evidence_class="computational_prediction"` and an explicit note.

## Interpretation rules (enforced in docs + labels)

- Predicted binding ≠ degradation; ipTM/pTM ≠ affinity; affinity head ≠
  measured IC50. Report all three with engine + version + seed context.
- Agreement between Boltz-2 and Chai-1 on pose is stronger *computational*
  evidence than either alone — still not experimental evidence.
- Missing/failed runs are recorded as failures; a failed prediction is
  never treated as a negative binding result.
- Force fields/MD around oligomer poses remain feasibility-gated
  (no validated PET-oligomer parametrisation in this project).

## Status

Boltz-2: integration-tested with fake binary (Phase 7). Chai-1:
integration-tested through the service with a fake `chai-lab` CLI
(Sprint 2/3). Real inference awaits `boltz`/`chai_lab` installs on GPU
hosts; no comparative Boltz-vs-Chai benchmark has been run (protocol:
STRUCTURE_BENCHMARKS.md).
