# Claim-extraction annotation guideline (WP10 offline kit)

## Status and scope

This directory contains a **blank annotation template**, this guideline, and the
offline scorer in `src/enzyme_x/evaluation/annotation.py`. The template has 30
empty paper slots so a future selection can be recorded without changing the
schema. It does **not** contain a selected paper list, a gold label, a cassette,
or a result from a live literature search. Paper selection and live cassettes
remain blocked by the Phase 3 environment gate. Synthetic claims in the unit
tests are fixtures only; they are not scientific evidence.

A human annotator must create and review any gold labels. A model must not grade
its own output as ground truth, and computational predictions must never be
promoted to experimental labels.

## 1. Future paper selection (live work only)

When network access and the required provider responses are available, select
approximately 30 open-access papers using a pre-registered, reproducible query.
Record the exact query, filters, retrieval timestamp, provider, result count,
and deterministic ordering before annotating. Deduplicate by DOI/PMCID and
retain the selection manifest with the annotation version. Do not hand-pick
papers because they contain convenient answers. The blank slots are not a
substitute for that manifest.

The selection step is deliberately not implemented as a network call here.
No publication identifier, title, year, or open-access status has been filled
in by this kit.

## 2. What is one claim?

Annotate one distinct, source-supported assertion per row. A claim should
identify the publication and, when applicable, the protein, substrate,
claim type, endpoint/metric, experimental conditions, and assay method. Keep
repeated measurements as separate claims and assign each a stable `match_key`
or `claim_id`; otherwise the scorer cannot distinguish them reliably.

Use the source location and an exact supporting text span where available.
Record whether the statement is a curated database association, a structured
experimental measurement, or a literature assertion. An abstract mention is
not automatically an experimentally validated measurement. Preserve
`oligomer_only` and other qualifications rather than upgrading them to a
stronger claim.

Do not infer a missing value, convert units silently, or turn an absent value
into zero. Keep the reported value text and uncertainty/conditions alongside
the numeric `value` and `unit` fields when those are available.

## 3. Blank claim fields

The `claim_template` object in `blank_gold_labels.json` lists the fields. The
important fields are:

- `claim_id`, `match_key`: stable local annotation identifiers;
- `publication_id`, `protein_id`, `claim_type`, `substrate`, `endpoint`:
  claim identity used for conservative matching;
- `value`, `value_text`, `unit`, `conditions`, `assay_method`: reported
  measurement and its context;
- `evidence_type`, `experimental_validation`: evidence classification, not a
  model confidence score;
- `source_location`, `extracted_text`: traceability to the source;
- `review_status`, `annotator`, `notes`: human review and provenance.

Leave fields null when unknown. Use `review_status` to record pending,
accepted, or disputed annotations; a disputed claim must not silently become
gold. Adjudicate disagreements and preserve the decision and annotator version.

## 4. Offline scoring

Load predicted and reviewed gold claims as mappings (Pydantic models with a
`model_dump` method also work), then call:

```python
from enzyme_x.evaluation.annotation import score_annotations

result = score_annotations(predicted_claims, gold_claims)
```

Matching is one-to-one and conservative. By default, identity uses publication,
protein, claim type, substrate, endpoint, and conditions; value and unit are
excluded from identity so a wrong measurement can still be assessed for value
and unit accuracy. A caller-supplied `match_key`/`dedup_key` is the explicit
way to identify repeated measurements. Claims lacking enough identity
information are not accidentally matched. Identical claim IDs are preferred
when multiple claims share a semantic bucket. Existing `ExtractedClaim` models
are accepted directly; their nested `content` measurement fields are used as a
fallback when top-level fields are absent.

The counts are:

- **TP**: a predicted claim matched to one gold claim;
- **FP**: an unmatched predicted claim;
- **FN**: an unmatched gold claim.

Precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, and F1 is
`2TP / (2TP + FP + FN)`. Precision, recall, unit accuracy, and value accuracy
carry Wilson score intervals (95% by default). Undefined rates have a null
point value and the Wilson `[0, 1]` interval for `n=0`; they are not reported
as zero or 100% correct.

F1 is not a binomial proportion. The returned F1 `low`/`high` values are
Wilson-score bounds for the equivalent ratio `2TP/(2TP+FP+FN)` and are
explicitly labelled descriptive, not a calibrated F1 confidence interval.
Use the precision and recall Wilson intervals for the primary small-sample
uncertainty statements.

### Unit and value accuracy

These rates are calculated over **matched claims**, separately from claim
precision/recall:

- **Unit accuracy**: among matched claims with a gold unit, whether the
  predicted unit is equal after whitespace normalization. Case is retained;
  no unit conversion or chemical equivalence is assumed. A missing predicted
  unit is incorrect. Matches without a gold unit are skipped and counted.
- **Value accuracy**: among matched claims with a finite numeric gold value,
  whether the predicted numeric value agrees. Missing, non-numeric, NaN, and
  infinite predicted values are incorrect. The default is exact numeric
  equality; `value_tolerance` and `relative_tolerance` must be supplied
  explicitly if a tolerance is intended.

A matched claim with a wrong unit or value still counts as a claim-level TP,
but it lowers the corresponding accuracy rate. This separation prevents a
wrong measurement from being hidden by a high claim-match count. The result
also includes match details and unmatched-claim identifiers for audit.

## 5. Review and retention

Keep the blank template, guideline, selection manifest (once live selection is
permitted), annotation version, annotator/reviewer identities, and score output
together. Never overwrite a reviewed gold version in place; create a new
version and record conflicts. No score in this offline kit is a claim about
real extraction performance until real, reviewed annotations exist.
