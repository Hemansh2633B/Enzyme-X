# 07 — Literature intelligence surface (Milestone 4)

Milestone 2 exposed two read-only literature tools over ingested records. This
document covers the Milestone 4 additions: **live federated literature access**
and the **one staged write** that turns papers into candidate evidence.

## Tools

| Tool | Permission | Risk | Egress | Roles | Service |
|---|---|---|---|---|---|
| `literature.search_literature` | network | read_only | pinned_upstream | all | `services_literature.search_literature` |
| `literature.get_publication` | network | read_only | pinned_upstream | all | `services_literature.get_publication` |
| `literature.get_open_access_full_text` | network | read_only | pinned_upstream | all | `services_literature.get_open_access_full_text` |
| `literature.get_references` | network | read_only | pinned_upstream | all | `services_literature.get_references` |
| `literature.get_citations` | network | read_only | pinned_upstream | all | `services_literature.get_citations` |
| `literature.get_publication_versions` | network | read_only | pinned_upstream | all | `services_literature.get_publication_versions` |
| `literature.compare_publication_versions` | network | read_only | pinned_upstream | all | `services_literature.compare_publication_versions` |
| `literature.extract_candidate_claims` | write | staged_write | pinned_upstream | supervisor, worker | `services_literature.extract_candidate_claims` |
| `literature.get_claim_evidence_spans` | read | read_only | none | all | `services_literature.get_claim_evidence_spans` |
| `literature.search`, `literature.get` | read | read_only | none | all | `services.literature_*` (Milestone 2, offline records) |

`literature.extract_candidate_claims` is registered only while
`ServerOptions.include_staged_writes` is true (default) and still needs an
authenticated caller with `tool:literature.extract_candidate_claims` (or
`mcp:write`) — it is not a trusted write and never becomes one.

## The egress profile

A boolean "network" flag was not enough: fixed official APIs and a caller-supplied
URL are not the same risk. `McpToolSpec.egress` now names the profile.

| Profile | Meaning | Registration | Policy |
|---|---|---|---|
| `none` | no egress | always | read/write rules only |
| `pinned_upstream` | URL built by Enzyme-X from a fixed provider base; `pinned_hosts` lists the hosts | even when `network_enabled=false` | skips `allow_network`, still needs authentication + `mcp:network`/a grant, never an arbitrary URL |
| `arbitrary_url` | caller-influenced URL (only `web.fetch_metadata`) | only when `network_enabled=true` | full `allow_network` policy + SSRF validation |

`network=True` with `egress=none` upgrades to `arbitrary_url` automatically, so
an omission cannot produce a permissive default. `pinned_upstream` without a
non-empty `pinned_hosts` is rejected at construction. The manifest exposes both
fields, so an operator can see exactly which hosts a deployment will talk to.

Same services, three surfaces: `enzyme-x literature <cmd>`, the MCP tool, and
`LiteratureService` calls in tests all run the identical code.

## Untrusted data, everywhere

Titles, abstracts and full text come from the open internet. Every live tool
result states it in the tool description, in the returned `warnings`, and in the
client layer's untrusted envelope. An injection-looking sentence inside a paper
is recorded as a flag on the claim and never acted upon — a unit test proves the
injected "99 %" never becomes a normalised value.

`literature.get_open_access_full_text` returns only OA text and xpath locators;
`literature.extract_candidate_claims` returns the evidence contract plus the
warning that no experiment or trusted claim was created.

## Resources and prompts

* Resource `enzyme-x://publication/{identifier}` — unchanged projection
  (id, title, journal, year, doi, pmid, pmcid) over *ingested* rows.
* Prompt `evidence_dossier` — a dossier plan that forces a fielded search, a
  version/retraction check, exact quotes with section or xpath, staging instead
  of assertion, and an explicit list of what the sources do not answer.

## Trying it

```bash
enzyme-x mcp inspect literature            # 11 tools with their egress profile
enzyme-x mcp describe literature.search_literature   # one tool: egress, pinned hosts, limits
enzyme-x literature federated "PET hydrolase" --limit 5
enzyme-x mcp call literature.get_publication --args '{"identifier": "10.1038/s41586-020-2149-4"}' \
  --role worker --actor alice              # denied: no grant, not authenticated
```

The native `mcp call` path is deliberately not authenticated, so live network
tools deny there. Use the CLI commands (which read the operator's configuration)
or an authenticated HTTP transport with grants.

## What is not verified here

No test hits a live provider, so rate limits, outages and response drift are
unverified by construction; the adapters are tested against recorded shapes. See
`docs/literature/README.md` for the source and evidence rules and
`docs/science/ENZYME_X_EVIDENCE_STATUS.md` §12–§13 for the status ledger.
