#!/usr/bin/env bash
#SBATCH --job-name=figure6-task4-log
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    set -- --fold "$SLURM_ARRAY_TASK_ID"
else
    set -- --summarize
fi
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.task4_nested --mode full --implementation "${IMPL:-corrected}" "$@"
