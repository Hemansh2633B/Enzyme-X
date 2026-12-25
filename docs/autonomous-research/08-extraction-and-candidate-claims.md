# Extraction and candidate claims

Extraction (`research_agents/agents.py`) produces *candidate* field dicts that
the orchestrator persists into `candidate_claims` with status `discovered`:

- **Structured-source path**: `structured_evidence` hints on a publication
  (e.g. from curated feeds) map to measurement candidates with value/unit/
  conditions — the only deterministic source of numeric candidates.
- **Deterministic path**: Phase 1 `DeterministicExtractor` over
  title/abstract — assertion/condition claims only (no invented numbers).
- **LLM path** (optional): validated `ExtractionOutput` mapped by
  `candidates_from_llm_output`; protein identity resolved by accession → name
  → synonym, left unresolved (never guessed) when unmatched.

Oligomer vs polymer material is preserved on the claim; computational
evidence is typed separately and can never masquerade as a measurement
(enforced again in verification). Raw payloads are retained for audit.
