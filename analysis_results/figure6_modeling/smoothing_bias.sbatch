#!/usr/bin/env bash
#SBATCH --job-name=figure6-r6-bias
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.smoothing_bias --mode full "$@"
