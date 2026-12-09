#!/usr/bin/env bash
#SBATCH --job-name=CN194ColMean
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --array=0-19%4
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/spatial_scale_cn194/outputs/column_mean_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/spatial_scale_cn194/scripts/full_vs_column_mean.py --repeat "$SLURM_ARRAY_TASK_ID"
