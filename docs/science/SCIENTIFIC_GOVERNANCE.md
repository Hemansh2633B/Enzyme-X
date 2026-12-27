# Scientific Governance (Sprint 6 consolidation)

The five evidence classes are preserved end-to-end and labelled on
every artefact Sprint 6 touches:

1. **Experimental measurement** — stored experiments only; created via
   ingestion/governance apply (verified + reviewed), never from
   predictions.
2. **Literature-reported claim** — candidate claims with exact source
   location; verification state explicit; contradictions retained.
3. **Computational prediction** — model outputs with intervals, AD
   status, model/dataset versions; uncertainty ≠ activity.
4. **Computationally generated hypothesis** — research questions,
   hypotheses, proposals; labelled hypothesis everywhere (reports
   close with "not established conclusions").
5. **Synthetic test data** — fixtures flagged `source=synthetic_test`;
   simulator plumbing results are simulation evidence, not science.

Human approval gates (unchanged, now also encoded as cycle stages):
evidence promotion, dataset-version changes, champion promotion,
material conclusions, eligibility-rule changes. Autonomous components
propose, analyse, compare and schedule computational work; they never
declare experimental success, never optimise against locked test
labels, and never treat uncharacterised proteins as confirmed negatives.

Retrospective AL gains, plateau directions and self-improvement
proposals are computational analyses over recorded evidence — their
recommendations enter the record as proposals requiring review.
