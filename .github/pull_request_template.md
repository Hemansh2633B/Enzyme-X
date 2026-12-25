## Summary


## Scientific-integrity impact
- [ ] No fabricated data; provenance preserved
- [ ] Evidence categories kept distinct (experimental ≠ computational ≠ hypothesis)
- [ ] Dataset/model versions remain immutable/append-only

## Tests
- [ ] New/updated tests included
- [ ] `ruff check` + `ruff format --check` pass
- [ ] `mypy src/enzyme_x` passes
- [ ] `pytest -q` passes
- [ ] Frontend `tsc -b && npm run build` (if UI touched)

## Notes
Breaking changes / migrations / dependency changes & rationale:
