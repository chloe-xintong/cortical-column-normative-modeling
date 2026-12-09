#!/usr/bin/env bash
#SBATCH --job-name=RidgeAlpha0
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-19%4
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/representation_step1/outputs/plateau_alpha0_slurm_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/representation_step1/scripts/run_plateau_alpha0.py --repeat "$SLURM_ARRAY_TASK_ID"
