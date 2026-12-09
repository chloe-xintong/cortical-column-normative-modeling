#!/usr/bin/env bash
#SBATCH --job-name=baseline_feat
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-192%40
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/baseline_methods/logs/feat_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/baseline_methods
export OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python build_subject.py --index "$SLURM_ARRAY_TASK_ID"
