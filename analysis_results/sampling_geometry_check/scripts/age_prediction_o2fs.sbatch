#!/usr/bin/env bash
#SBATCH --job-name=o2fs_age
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-19
#SBATCH --output=analysis_results/sampling_geometry_check/age_prediction/slurm_%A_%a.out
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/sampling_geometry_check/scripts/age_prediction_o2fs.py --stage fit --task "$SLURM_ARRAY_TASK_ID"
