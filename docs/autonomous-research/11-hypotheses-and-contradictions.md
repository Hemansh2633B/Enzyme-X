# Hypotheses and contradictions

`research/hypotheses.py` proposes hypotheses deterministically from ML gaps,
experimental-data gaps, contradictory claims, and predictor findings. Rules:

- Statements are dataset-relative ("in the currently indexed dataset");
  absolute phrases ("no one has ever", "first ever", "never been investigated",
  "unprecedented") are sanitised away.
- Each hypothesis records supporting/contradictory evidence references,
  assumptions, related proteins/substrates and a measurable outcome.
- Status (`proposed`, `under_investigation`, `supported_by_existing_evidence`,
  `contradicted`, `inconclusive`, `rejected`, `archived`) moves only on
  deterministic evidence rules (`refresh_hypothesis_statuses`), never on
  confidence scores. Confidence is capped at `low` for proposals.

Contradictions are first-class: verification flags both the new claim and any
verified sibling candidate, stores the conflicting values/publications, and
the synthesizer must list them. Nothing auto-resolves a contradiction —
a human review (or new condition-complete evidence) does.
