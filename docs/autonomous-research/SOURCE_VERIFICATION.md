# Source Verification (Sprint 6D, §17)

Every factual claim in Enzyme-X carries an evidence class and a
verification state; the pipeline is deterministic-first:

- **Retrieval**: Europe PMC adapter with DOI/PMID identity
  (`publication_identity`), deduplication against stored publications
  (`existing_publication_identities`), ranking, and ingestion with
  source metadata + retrieval timestamps. Publication date is stored
  as *publication* date — never experiment date.
- **Extraction**: candidates preserve `extracted_text` (exact source
  location where available) — page/figure/quote fields are never
  manufactured; dedup key includes publication + protein + endpoint +
  value + unit + extracted text.
- **Verification** (`verification.verify_and_audit`): deterministic
  checks (substrate resolution, unit plausibility, duplicate-of-
  experiment, contradiction detection against stored claims with
  relative-threshold value conflicts). States: verified / partially /
  unverified / contradictory / rejected — an LLM repeating a claim
  cannot upgrade its state.
- **Governance** (`governance.py`): review → apply (only then does a
  candidate become an Experiment, via the Phase 1 ingestion service
  with full provenance) → rollback retained. Contradictions are stored
  and surfaced (`/research/claims/contradictions`), never suppressed.

Human approval is required for evidence promotion, dataset-version
changes, champion promotion, material conclusions, and eligibility
rule changes (§35). The cycle's `human_review` stage encodes this as a
hard gate (`awaiting_human_review`), not a prompt suggestion.
