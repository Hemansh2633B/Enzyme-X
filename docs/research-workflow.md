# Research workflow

`ResearchCoordinator` (`src/enzyme_x/research/coordinator.py`) executes a
research query end-to-end and records an `IngestionRun` with the original
topic, expanded terms, and exact parameters.

```
enzyme-x research "PET-degrading enzymes" --substrate PET
        │
        ▼
1. Interpret topic → deterministic term expansion
   (PETase, PET hydrolase, polyethylene terephthalate hydrolase,
    cutinase PET degradation, enzymatic PET depolymerization, MHETase, …)
        │
2. PAZy discovery (paginated, substrate-filtered) ──► proteins stored
        │
3. UniProt enrichment by accession (graceful per-record failures)
        │
4. Europe PMC search per term (cursor pagination)
        │
5. Publication↔protein matching
   • strong: PAZy literature DOI == publication DOI
   • textual: protein identifier in title/abstract (reason recorded)
        │
6. Optional open-access full text (PMCID + OA only)
        │
7. Deterministic evidence extraction (classified, pending review)
   (+ optional LLM extraction when configured)
        │
8. Persist idempotently; finish ingestion run; print summary
```

Failure semantics: if Europe PMC is down, the run records the degradation
and still returns stored PAZy/UniProt results. If PAZy is down, literature
discovery still proceeds. Nothing is fabricated to fill gaps.

Matching a search term or a textual mention never establishes biological
activity — matched publications link to proteins as
`literature_match:strong|textual` relationships, and their extracted claims
stay `literature_assertion` pending human review.

## Offline equivalent

`uv run python scripts/demo_offline.py` runs the identical coordinator
against fixture responses transcribed from the real source schemas and
asserts that a second identical run creates zero new rows.
