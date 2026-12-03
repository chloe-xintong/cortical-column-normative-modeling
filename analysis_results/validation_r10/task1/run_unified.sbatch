#!/usr/bin/env bash
#SBATCH --job-name=r10-task1
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=analysis_results/validation_r10/logs/task1_%A_%a.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
PY=/home/apps/ubuntu-22.04/anaconda3/bin/python
if [[ "${SUMMARIZE:-0}" == 1 ]]; then exec $PY analysis_results/validation_r10/task1/run_unified.py --summarize; fi
exec $PY analysis_results/validation_r10/task1/run_unified.py --repeat "$SLURM_ARRAY_TASK_ID"
