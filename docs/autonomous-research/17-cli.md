# CLI

Legacy Phase 1 behaviour moved under the group: `enzyme-x research query
"<topic>"` (formerly `enzyme-x research <topic>`).

Autonomous research:

```bash
enzyme-x research start "Improve PET TPA-release coverage" --iterations 2
enzyme-x research run <session-id> --iterations 3     # resume
enzyme-x research status <session-id>                 # JSON summary
enzyme-x research sessions                            # list
enzyme-x research gaps|questions|hypotheses <session-id>
enzyme-x research claims <session-id> --status verified
enzyme-x research review <claim-id> --action accepted --reviewer alice --reason "checked source"
enzyme-x research apply <claim-id>
enzyme-x research rollback <claim-id> --reason "wrong unit"
enzyme-x research promote <model-id>                  # manual champion
enzyme-x research promote-auto <session-id>           # policy evaluation
enzyme-x research cancel <session-id>
enzyme-x research report <session-id>                 # full JSON report
```

Agents:

```bash
enzyme-x agents providers   # config summary, never secrets
enzyme-x agents prompts     # versioned prompt list
enzyme-x agents explain critic
```

Service errors print `Error: ...` and exit 1 (no tracebacks), matching the
Phase 3 CLI guard pattern. Add `--llm` to `research start` only when an
OpenAI-compatible endpoint is configured (`ENZYME_X_LLM_BASE_URL`,
`ENZYME_X_LLM_MODEL`); deterministic mode is the default.
