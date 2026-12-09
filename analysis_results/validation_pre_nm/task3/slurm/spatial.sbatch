#!/usr/bin/env bash
#SBATCH --job-name=PRENM_spatial
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=48:00:00
#SBATCH --array=0-319%8
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/validation_pre_nm/task3/spatial_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/validation_pre_nm/task3/scripts/run_models.py --stage spatial --task "$SLURM_ARRAY_TASK_ID"
