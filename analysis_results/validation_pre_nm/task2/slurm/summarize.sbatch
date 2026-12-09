#!/usr/bin/env bash
#SBATCH --job-name=PRENM_ReadoutCI
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/validation_pre_nm/task2/summary_%j.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/validation_pre_nm/task2/readout_sensitivity.py --summarize
