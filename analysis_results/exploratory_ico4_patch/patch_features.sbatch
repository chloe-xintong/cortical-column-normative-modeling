#!/usr/bin/env bash
#SBATCH --job-name=sse1-features
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=analysis_results/exploratory_ico4_patch/logs/features_%j.out
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
exec /home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/exploratory_ico4_patch/patch_features.py --mode full
