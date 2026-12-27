# Research Reporting (Sprint 6F, §25–26)

`research/report.py` builds a reproducible report from persisted
records only — no prose is generated from thin air:

```bash
enzyme-x research loop report <session_id> [--output-dir DIR]
# writes research_report_<hash>.{json,md} with content_sha256 seal
```

Sections: executive summary (question, status, iterations, principal
limitations) · evidence (open gaps, claim counts, contradictions —
labelled literature_claim, verification required) · iteration outcome
(before/after indicators, scorecard) · plateau analysis ·
active learning (recent runs + retrospective evaluations, with the
"scores are not activity predictions" note) · resources (budget vs
consumed) · limitations. Hypotheses/predictions are explicitly marked
as not established conclusions. The JSON is the machine-readable
report; Markdown is a rendering of the same dict (single source).

## Iteration comparison (§26)

`research loop compare <a> <b>` / `POST /research/comparisons`:
metric deltas between iterations' indicators, within-iteration change,
gap open/resolve transitions, AL runs between iterations — plus
**confound flags** (dataset identity change, cross-session) that must
be read before any delta is called improvement. Comparisons persist in
`research_comparisons` and appear in the dashboard Research Centre
with their confounded status.
