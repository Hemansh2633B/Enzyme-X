#!/usr/bin/env bash
# Local (non-scheduler) embedding shard run, CPU-safe fallback.
set -euo pipefail
: "${SEQ_FILE:?set SEQ_FILE to a JSONL of id/sequence}"
: "${MODEL:=fixture-test}"
: "${OUT_ROOT:=hpc/reports/embeddings-local}"
PYTHONPATH=src python3 -m enzyme_x.hpc.worker \
  --input "${SEQ_FILE}" --model "${MODEL}" --out "${OUT_ROOT}" --workers "${WORKERS:-1}"
