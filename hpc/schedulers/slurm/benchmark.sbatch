#!/usr/bin/env bash
#SBATCH --job-name=enzyme-x-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/reports/%x-%j.out
set -euo pipefail
PYTHONPATH=src python3 hpc/benchmarks/throughput.py --n 500 --model "${MODEL:-fixture-test}"
