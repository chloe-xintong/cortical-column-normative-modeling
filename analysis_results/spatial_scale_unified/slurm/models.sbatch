#!/usr/bin/env bash
#SBATCH --job-name=SpaceRidge
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=48:00:00
#SBATCH --array=0-319%8
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/spatial_scale_unified/outputs/model_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/spatial_scale_unified/scripts/run_models.py --task "$SLURM_ARRAY_TASK_ID"
