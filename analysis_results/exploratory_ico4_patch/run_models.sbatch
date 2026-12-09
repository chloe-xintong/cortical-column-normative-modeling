#!/usr/bin/env bash
#SBATCH --job-name=sse1-ridge
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=analysis_results/exploratory_ico4_patch/logs/ridge_%A_%a.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
exec /home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/exploratory_ico4_patch/run_models.py --repeat "$SLURM_ARRAY_TASK_ID"
