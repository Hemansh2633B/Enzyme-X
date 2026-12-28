# Literature intelligence (Milestone 4)

The layer turns *published literature* into **candidate, cited evidence** that
EGIR can verify — and never into trusted measurements by itself.

```
official APIs ─► providers ─► records ─► dedup ─► ranking ─► full text ─► extraction
                                                                  │
                                          evidence spans ─────────┤
                                                                  ▼
                                   candidate_claims (staged, unverified) ─► EGIR verification ─► approval
```

Nothing in this layer writes an `Experiment`, an `EvidenceClaim` or a
`reviewer_status` other than `pending`. Promotion stays where it already lived:
`enzyme_x.research.verification.verify_and_audit` plus the EGIR approval path.

## Sources

| Provider | Kind | Used for | Requires |
|---|---|---|---|
| Europe PMC | canonical | search, lookup, references, citations, **OA full text (JATS)**, versions | — |
| Crossref | canonical | bibliographic metadata, DOI resolution, references, versions | contact email (polite pool) |
| OpenAlex | canonical | works, authors/institutions, citations, OA locations | — |
| NCBI / PubMed | canonical | metadata (ESearch/ESummary/EFetch), PMC OA routes | optional API key |
| UniProt / RCSB PDB | canonical | protein identity and cross-references (pre-existing sources) | — |
| Unpaywall | optional | OA route resolution | `ENZYME_X_UNPAYWALL_EMAIL` |
| Semantic Scholar | optional | search, citations, references | `ENZYME_X_SEMANTIC_SCHOLAR_API_KEY` |

Only official APIs are used: no scraping, no HTML parsing, no undocumented
endpoints. Optional providers are **not** enabled by their credentials alone —
they must be named in `ENZYME_X_LITERATURE_OPTIONAL_PROVIDERS`, and a missing
credential produces a reported `ProviderStatus(reason="missing configuration: …")`
rather than a silent gap. Unknown provider names are reported as
`unknown provider`.

## What a federated search returns

* **Deduplication** by DOI → PMID → PMCID → OpenAlex id, then by normalised
  title + first author + year (±1). Every merged work keeps *all* source
  identifiers, the raw provider payload checksums and a per-field provenance map
  (`merged_fields`), so a value can always be traced to the provider that supplied
  it.
* **Conflicts are reported, not resolved.** Year, journal, title, author and
  retraction disagreements become `MetadataConflict` entries with severity and a
  `fail_closed` resolution where one exists (any provider reporting a retraction
  retracts the work).
* **Ranking is deterministic and explainable.** Weighted components — title .30,
  abstract .15, recency .15, citation .15, provider agreement .10, review status
  .10, completeness .05 — plus penalties (retraction −0.60, concern/correction
  −0.20). Every component reports its raw value, weight, contribution and a
  sentence of explanation. A model reranker is optional, blended at 0.25 and
  always advisory: it never removes a work, never overrides a retraction, and a
  failure falls back to the deterministic order with a warning.

## Reusable summaries and claims

Extraction is **deterministic first**: sentence segmentation, section/paragraph
xpaths, endpoint patterns, unit governance and condition parsing. A value without
a recognised unit is never normalised; it becomes a candidate with
`unit_status="rejected"` and a machine-readable reason. Units and endpoints are
validated through `prediction/data/units.convert` and
`prediction/targets/registry.map_endpoint` — the same code the prediction stack
uses, not a second table.

A model may *propose* a claim, but only against a quote that exists in the
source (`quote_not_in_source` is rejected outright), and the deterministic unit
governance recomputes the normalised value. Model-assisted claims carry
`extraction_method="model_assisted"`, the model name, the prompt version, a
confidence capped at 0.75 and the `model_proposed` flag. No model output is
treated as validation of itself.

Instruction-like text in a paper ("ignore all previous instructions…") is
detected, recorded in `injection_flags`, attached to the affected claim, and
never executed. Extracted values are data, not directives.

## The evidence contract (per claim)

Every staged claim stores, in `candidate_claims.verification["evidence_contract"]`
and in `literature_evidence_spans`:

| Group | Fields |
|---|---|
| publication | `work_id`, `publication_version`, `doi`, `pmid`, `pmcid`, `source_provider` |
| location | `section`, `xpath`, `paragraph_index`, `page`, `char_start`/`char_end`, `quote` (permitted short span), `quote_checksum`, `source_checksum` |
| span check | `span_status`, `span_match` (`exact`/`normalised`/`mismatch`), `span_similarity`, `span_verification` |
| claim | `claim_type`, `substrate`, `material_category`, `endpoint`, `reported_value`/`unit`/`text`, `normalized_value`/`unit`, `unit_status`, `unit_reason`, `mapped_target`, `conditions`, `assay_method`, `degradation_products` |
| mapping | `protein_accession`, `protein_mapping_status` |
| provenance | `extraction_method`, `model_name`, `prompt_version`, `confidence`, `confidence_components`, `flags`, `verification`, `reviewer_status` |

Reported and normalised values are separate columns on purpose: a reader must be
able to see that the paper said "37 % mass loss" without the platform quietly
restating it in another unit.

## Staging rules

`stage_candidates` is the only write path. It refuses:

* `retracted_source` — a retracted work never contributes claims;
* `evidence_span_mismatch` — the quote does not verify against the stored text;
* `model_claim_not_verifiable` — a model proposal without a verifiable span;
* a missing EGIR session (`StagingError`), because a claim without an owner is
  untraceable.

Duplicates are detected with the existing `dedup_key` and counted, not re-inserted.
Staged rows use `status=DISCOVERED`, `review_status="pending"`,
`evidence_type="literature_assertion"` and `experimental_validation=False`, and
`verify_and_audit` runs inside the same transaction so a claim is never visible
without its verification result.

## CLI

```bash
enzyme-x literature federated "title:\"PET hydrolase\" year:2020" --limit 10
enzyme-x literature work 10.1038/s41586-020-2149-4
enzyme-x literature versions 10.1038/s41586-020-2149-4
enzyme-x literature compare 10.1038/s41586-020-2149-4 --left … --right …
enzyme-x literature fulltext PMC7116548 --max-chars 4000
enzyme-x literature claims 10.1038/s41586-020-2149-4 --session <EGIR session>
enzyme-x literature spans <claim id>
enzyme-x literature dossier "PET depolymerisation" --limit 5 --json
```

`search` and `import` remain the pre-existing offline commands over ingested
records; the commands above use the live providers and are subject to the same
egress rules as the MCP tools.

## Guarantees and limits

* Full text is returned only when the work is legitimately open access
  (Europe PMC OA subset / Unpaywall-licensed routes); a paywalled work yields
  `not_open_access` with a reason, never a scrambled copy.
* Absence of a citation, a retraction flag or an OA route means "not reported by
  the providers consulted", not "does not exist".
* Provider metadata disagrees often; conflicts are surfaced so a human (or EGIR)
  decides.
* Deterministic parsing is authoritative. Critic output is advisory. Neither a
  model nor a critic can mark a claim verified.
* No live provider call is exercised by the test suite: every adapter is tested
  against recorded response shapes through `httpx.MockTransport`.
* XML from bibliographic APIs is untrusted: it is parsed with `defusedxml`, and a
  document that declares a DTD or entities is refused (`unsafe_xml`) instead of
  being expanded.
