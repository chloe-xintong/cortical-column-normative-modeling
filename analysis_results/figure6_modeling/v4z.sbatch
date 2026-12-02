#!/usr/bin/env bash
#SBATCH --job-name=figure6-v4z
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=analysis_results/figure6_modeling/outputs/logs/v4z_%A_%a.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
if [[ "${SUMMARIZE:-0}" == 1 ]]; then
  exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.v4z --mode full --summarize
fi
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.v4z --mode full --fold "$SLURM_ARRAY_TASK_ID"
