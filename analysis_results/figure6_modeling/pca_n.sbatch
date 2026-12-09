#!/usr/bin/env bash
#SBATCH --job-name=figure6-pcan
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=analysis_results/figure6_modeling/outputs/logs/pca_n_%j.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
exec /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.figure6_modeling.pca_n --mode full
