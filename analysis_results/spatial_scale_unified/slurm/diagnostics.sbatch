#!/usr/bin/env bash
#SBATCH --job-name=SpaceDiagnose
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --array=0-160%4
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/spatial_scale_unified/outputs/diagnostic_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/spatial_scale_unified/scripts/run_models.py --diagnostics --task "$SLURM_ARRAY_TASK_ID"
