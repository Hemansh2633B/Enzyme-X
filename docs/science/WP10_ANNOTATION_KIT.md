# WP10 — offline annotation kit

**Status:** offline code/fixture deliverable complete; live paper selection, real
human gold labels, T2, and cassettes remain `BLOCKED_LIVE`.

## Deliverables

- `docs/science/annotation/blank_gold_labels.json` — valid blank template with
  30 empty paper slots, a null claim schema, and a selection manifest marked
  `not_run`. No publication or gold claim has been invented.
- `docs/science/annotation/ANNOTATION_GUIDELINE.md` — annotation, evidence,
  review, matching, and scoring rules.
- `src/enzyme_x/evaluation/annotation.py` — deterministic one-to-one claim
  matching and synthetic-annotation scoring.
- `tests/unit/test_annotation_scoring.py` — synthetic fixtures only.

The scorer reports claim-level precision, recall, and F1, with Wilson intervals
for precision/recall and explicitly labelled descriptive Wilson-ratio bounds
for F1. It also reports unit and value accuracy over matched claims with the
corresponding gold field present. Units are not converted, missing values are
not zero, and undefined rates remain null rather than being presented as
perfect scores.

## What was not done

No live paper selection, human annotation, gold-label creation, cassette
capture, T2 feasibility decision, or real extraction evaluation was performed.
The tests use synthetic dictionaries and do not constitute scientific evidence.
