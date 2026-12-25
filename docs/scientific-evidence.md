# Scientific evidence model

## Evidence categories (never collapsed)

1. **Experimental** — experimentally observed. In Phase 1 this is used only
   for structured assay measurements imported from the PAZy assay dataset
   (`experiments` rows and their claims). Such claims still enter the
   review queue as `pending`.
2. **Curated** — curated database association, e.g. a PAZy
   protein–substrate association. Carries the source's own verification
   flag and `oligomer_only` status verbatim.
3. **Computational** — computational prediction. Reserved for future phases;
   nothing in Phase 1 emits these, and they must never be presented as
   experimental results.
4. **Literature assertion** — a publication states something, but Enzyme-X
   retrieved no directly supporting experimental detail. Abstracts alone
   fall here by design. `experimental_validation` is always `false`.
5. **Unknown** — unknown or insufficient evidence. Missing values remain
   `null`, distinct from zero.

## Claim structure

Each `EvidenceClaim` (see §6 of the Phase 1 prompt) records: `claim_id`,
protein (+publications/substrate links), `claim_type` (substrate activity,
oligomer activity, degradation product, assay condition, organism, …),
free-form `content`, the verbatim `extracted_text` where applicable,
`source_location` (section/table/figure/page/supplementary), extraction
method (`deterministic` | `llm`), review status, source database + record
id + URL, transformation version, and extraction timestamp.

Example (illustrative, not a real record):

```json
{
  "claim_id": "claim_example_001",
  "protein_id": "protein_example_001",
  "claim_type": "substrate_activity",
  "substrate": "PET",
  "evidence_type": "curated",
  "publication_id": "publication_example_001",
  "source_location": {"section": null, "table": null, "figure": null, "page": null},
  "extraction_method": "deterministic",
  "review_status": "pending",
  "experimental_validation": false
}
```

## Extraction methods

* **Deterministic** (`extraction/deterministic.py`): conservative rules.
  PAZy associations → curated claims (oligomer-only ⇒ oligomer-activity
  claim); assay measurements → experimental claims (still pending review);
  publication text → literature-assertion claims locating substrates,
  degradation products (TPA/MHET/BHET/…), temperatures and pH with the
  supporting snippet retained.
* **LLM** (`extraction/llm.py`, optional): OpenAI-compatible local endpoint;
  output validated against the claim schema; claims without verbatim source
  support are dropped; evidence type is downgraded away from
  `experimental`; always `pending` + `experimental_validation=false`.
  Disabled unless `ENZYME_X_LLM_BASE_URL` and `ENZYME_X_LLM_MODEL` are set.

## Human review

States: `pending → accepted | rejected | requires_clarification`.

```bash
enzyme-x evidence list --status pending
enzyme-x evidence review claim_... --status accepted --note "verified against Table 1"
# or: POST /api/v1/evidence/{claim_id}/review
```

Re-ingestion never duplicates a claim (content dedup key) and never resets
its review status.

## Integrity rules enforced

Never fabricate proteins, sequences, measurements, publications, or DOIs;
never invent assay conditions; never treat sequence/name similarity as proof
of function; never merge ambiguous identities; never overwrite original
measurements or contradictory annotations; keep negative/inconclusive
findings; distinguish oligomer from polymer evidence; label predictions as
predictions. See README §"Evidence classification".
