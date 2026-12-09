#!/usr/bin/env bash
#SBATCH --job-name=figure6-protocol
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=04:00:00
# No array: point estimates (or MODE_ARGS=--summarize-bootstrap). Array 0-19: bootstrap jobs.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then set -- --job "$SLURM_ARRAY_TASK_ID"; else set -- ${MODE_ARGS:-}; fi
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.protocol_effect --mode full "$@"
