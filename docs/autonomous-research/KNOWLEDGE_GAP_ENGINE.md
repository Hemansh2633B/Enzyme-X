# Knowledge-Gap Engine (Sprint 6D, §18)

Deterministic rules over stored evidence (`research/gaps.py:detect_gaps`)
— no LLM invents gaps. Each gap has a stable `gap_key`, category,
priority score with recorded rationale, related proteins/target,
supporting records, lifecycle status, and resolution via iteration
tracking. Sprint 6 additions:

| New rule | Detects |
|---|---|
| `uncertainty_uncalibrated:{target}` | champion without recorded uncertainty summary — interval claims unsupported |
| `material_undercharacterized_experiments` | numeric experiments lacking material category *and* conditions |
| `structure_coverage_low` | >50% of measured proteins without any stored structure |

Existing rules cover: missing sequence/identity, no experiments,
missing unit/conditions/publication, missing descriptors/embeddings,
empty index, pending claims, insufficient training data, no champion,
weak Spearman signal.

Prioritisation is by fixed rule severity × weight (rationale stored per
gap), consumed by planning (questions), acquisition (`gap_refs` →
gap components) and reports. `enzyme-x research gaps` and
`GET /research/gaps` expose the same records; the dashboard Research
Centre lists top open gaps for the selected scope.
