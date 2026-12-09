#!/usr/bin/env bash
#SBATCH --job-name=PRENM_representations
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=48:00:00
#SBATCH --array=0-19%4
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/validation_pre_nm/task3/representations_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/validation_pre_nm/task3/scripts/run_models.py --stage representations --task "$SLURM_ARRAY_TASK_ID"
