# WP6 / WP7 — blocked status report

**Date:** 2026-12-28 · **Branch:** `arena/33cb3ef5-enzyme-x`

## WP6 — closing the autonomous loop on real data

| Item | Status | Why |
|---|---|---|
| One full EGIR session (gaps → retrieval → staged claims → verification → review sheet → apply → new version → retrain → AL) on **real** data | **Blocked** | no corpus and no outbound network; an end-to-end run on fixtures would not be the thing asked for |
| Record/replay cassettes for Europe PMC / Crossref / OpenAlex / PubMed | **Not implemented** | the adapters already run through `httpx.MockTransport` fixtures (`tests/fixtures/`); a cassette *recorder* needs one live capture per provider, which cannot be made here. Shipping a recorder that has never recorded would be untested code with a confident name — the fixtures stay the honest mechanism until a live capture exists |
| Recover `publication_year` for the 31 DOIs (fill-if-missing, conflicts recorded) and rebuild as a new version | **Blocked** | needs the DOI worklist (DB) **and** Crossref/Europe PMC access; both absent |
| Chronological split if ≥3 qualifying year groups | **Blocked** | depends on the line above |
| Claim-extraction evaluation: annotation guideline, blank gold-label template for ~30 reproducibly-selected open-access papers, and a scorer (claim-level P/R/F1 with Wilson CIs, unit and value accuracy) | **Blocked at the annotation step only** | see below |
| One budget-capped advisory real-LLM run with token/cost logging | **Blocked** | no API key, no cost cap, no network; the existing layer already reports "not metered" honestly |

### On the claim-extraction gold set

The task forbids writing gold labels for a human. That leaves three separately deliverable pieces,
and their status is:

1. *Selection* of ~30 open-access PET-enzyme papers — needs Europe PMC/PMC OA access → blocked;
2. *blank* annotation template + guideline — deliverable without data;
3. scorer (claim-level precision/recall/F1 with Wilson intervals, plus unit and value accuracy) —
   deliverable and testable on synthetic annotations.

Items 2 and 3 are **not shipped in this pass**: they were the last items on the list and the session
budget went to WP1/WP2/WP3-gate/WP5 first, which is the priority order the task set. They are the
next concrete step and require no external access; `NEXT_EXPERIMENTS.md` lists them.

## WP7 — candidate generation (`discover`)

| Item | Status | Why |
|---|---|---|
| Homolog retrieval for the PET-hydrolase family from InterPro/Pfam (no hard-coded accessions) | **Blocked** | needs live InterPro/Pfam REST access; hard-coding family accessions from memory is exactly what the task forbids |
| Catalytic-motif / length / signal-peptide filters | **Not implemented** | meaningless without retrieved sequences |
| Sequence-identity clustering + "already in PAZy" marking | **Partly available** | the repo already clusters by identity (`prediction.splits.clustering`) and the variant audit reports families; wiring it into a `discover` command needs the corpus |
| Variant proposals from conservation + ESM-2 masked-marginal scores | **Blocked** | needs torch + weights (no `torch` in this environment; no hub access) |
| Ranked dossier with score, calibrated uncertainty, AD flag, nearest training protein, verified claims only, "why this might be wrong" | **Not implemented** | the ranking machinery (WP5) exists; a dossier built without candidates would be an empty shell |

**Deliberate decision:** no `discover` command was added that can only fail. When InterPro/Pfam
access and the corpus exist, the pieces are: `prediction.splits.clustering` (identity families),
`prediction.domain.applicability` (AD flags), WP5 metrics (rank-only output until magnitudes are
calibrated), and the harness (approval-gated tool calls, audited). `NEXT_EXPERIMENTS.md` records
this as the first post-HPC-network item.

## What is not claimed

No EGIR loop was closed, no year was recovered, no gold label exists, no LLM was called, no
candidate was generated. `EVIDENCE_STATUS.md` §8 and §14 are unchanged by this report.
