#!/usr/bin/env bash
#SBATCH --job-name=figure6-r9
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=analysis_results/figure6_modeling/outputs/logs/r9_%x_%j.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.depth_contrast_r9 --mode full --stage "${STAGE:-mask}"
