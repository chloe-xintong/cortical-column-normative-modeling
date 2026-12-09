#!/usr/bin/env bash
#SBATCH --job-name=figure6-task6
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
# STAGE=t | z (array: units 0-5, or 0-6 with R7=1) | z-summary; R7=1 selects the R7 cohort and A2
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
args=(--mode full --stage "${STAGE:?set STAGE}")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then args+=(--unit "$SLURM_ARRAY_TASK_ID"); fi
if [[ -n "${R7:-}" ]]; then args+=(--r7); fi
if [[ -n "${ZVAR:-}" ]]; then args+=(--z-variant "$ZVAR"); fi
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.task6 "${args[@]}"
