#!/usr/bin/env bash
# Usage: sbatch analysis_results/figure6_modeling/surface_csf/compute_subject.sbatch
#SBATCH --job-name=SurfCSF
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-192%24
#SBATCH --output=analysis_results/figure6_modeling/outputs/surface_csf/logs/slurm_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/surface_csf
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python compute_subject.py --index "$SLURM_ARRAY_TASK_ID"
