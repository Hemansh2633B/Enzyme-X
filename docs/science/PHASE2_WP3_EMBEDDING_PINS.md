# Phase 2 WP3 — pinned embeddings

**Status:** pin validation and fail-closed behavior verified offline; **live pins/embedding runs
`blocked_live`**.

**Basis:** WP0 `1ff4426`, WP1 `46b7b63`, WP2 `c5d3776`.
**No model revision was added or changed.**

These commands and probes record the frozen WP0 environment. Dependency availability is
environment-specific; in particular, the current CI dependency set may install Torch transitively.

## Offline validation actually run

```bash
PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python -m pytest \
  tests/unit/test_model_pinning.py tests/unit/test_embeddings.py -q
# 26 passed, 7 skipped

PYTHONPATH=src /tmp/enzyme-x-phase2-wp0/.venv/bin/python -m pytest \
  tests/integration/test_protein_intelligence.py -q
# 11 passed
```

In that frozen environment, the seven skips were explicit missing-dependency skips: six for absent
`torch` and one for absent `transformers`. They are not passing ESM-2 inference tests. The
integration tests use the fixture embedding model, not a pretrained ESM-2 checkpoint. A later
CI-like environment can instead skip all seven for absent `transformers` while Torch is installed;
the skip reason must be read from the test output rather than assumed.

A direct strict-config probe in that frozen environment produced:

```text
UnpinnedModelError: no pinned revision for facebook/esm2_t33_650M_UR50D:
embeddings would be 'latest' and not reproducible.
ValidationError: strict_revision is on but facebook/esm2_t33_650M_UR50D has no revision
ModuleNotFoundError: No module named 'torch'
```

`enzyme-x models pins --json` exited **0** and reported `pinned: false`, `revision: null`, and
`source: null` for all three registered models:

- `facebook/esm2_t12_35M_UR50D`
- `facebook/esm2_t30_150M_UR50D`
- `facebook/esm2_t33_650M_UR50D`

The existing `configs/model_pins.json` therefore remains deliberately unpinned. No hash was
invented, and no historical `latest` vectors were relabelled as pinned.

## Why live embedding execution is blocked

WP0 found no `/dev/nvidia*`, `nvidia-smi` exit **127**, and no torch installation. The Hugging Face
base-host probe failed with `ConnectError: TLS/SSL connection has been closed (EOF) (_ssl.c:992)`;
that probe was reachability-only and did not validate a model revision or REST operation. There
are no real corpus sequences in this checkout from which to compute a coverage denominator.

Consequently embedding coverage, ESM-2 dimensions, runtime, memory use, and model metrics are
**N/A**, not zero. No single-device or multi-device speedup is claimed.

## Unblocking procedure

On a networked host with the actual runtime dependencies, first obtain a commit hash from the
model hub's live response or an actual model run log. Then record that exact value and its real
source; the placeholders below are not values to copy:

```bash
enzyme-x models pin <model-id> --revision <verified-commit-hash> --source <actual-source>
enzyme-x models pins --json
```

For a reproducible artifact-producing run, enable the existing strict guard and use the same
model id/revision consistently:

```bash
ENZYME_X_PROTEIN_REQUIRE_PINNED_REVISION=1 \
  enzyme-x embeddings generate --all --model-name esm2 \
  --model-id <model-id> --revision <verified-commit-hash>
```

Before running, verify the actual database contains the intended proteins and retain the dataset
id/version/checksum, resolved model revision, device/dtype, and output metadata. The locked test
remains unevaluated.
