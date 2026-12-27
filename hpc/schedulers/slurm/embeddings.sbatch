#!/usr/bin/env bash
#SBATCH --job-name=enzyme-x-embeddings
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/reports/%x-%j.out
# One shard per array task. SEQ_FILE/MODEL/OUT_ROOT come from the caller.
set -euo pipefail
: "${SEQ_FILE:?set SEQ_FILE to a JSONL of id/sequence}"
: "${MODEL:=esm2-650m}"
: "${OUT_ROOT:=hpc/reports/embeddings}"
mkdir -p "${OUT_ROOT}/shard-${SLURM_ARRAY_TASK_ID:-0}"
PYTHONPATH=src python3 -m enzyme_x.hpc.worker \
  --input "${SEQ_FILE}" \
  --model "${MODEL}" \
  --out "${OUT_ROOT}/shard-${SLURM_ARRAY_TASK_ID:-0}" \
  --workers 1
