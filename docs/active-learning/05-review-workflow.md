# Active Learning — Review Workflow

Recommendations are *suggestions*. Human reviewers decide via
`POST /active-learning/recommendations/{run_id}/candidates/{id}/review`
(CLI dashboard equivalent actions):

- `approved` — prioritise for measurement planning;
- `rejected` — do not pursue (reason in note);
- `deferred` — revisit later;
- `investigated` — measurement/consideration already happened elsewhere.

Each action stores an `ActiveLearningReview` (actor string, note, timestamp)
without mutating the candidate scores. There is no shipped authentication;
the reviewer string is an audit label (see dashboard limitations).

Status vocabulary on candidates distinguishes
`experimentally_uncharacterized` from `partially_characterized` so reviewers
see what is actually missing.
