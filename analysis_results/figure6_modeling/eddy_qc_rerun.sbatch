#!/usr/bin/env bash
#SBATCH --job-name=eddy-qc-rerun
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
# Array over rows of outputs/pre_fig7_checks/eddy_qc_rerun_manifest.csv (QC only).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
REPO=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
exec bash "$REPO/analysis_results/figure6_modeling/eddy_qc_rerun.sh" \
  "$REPO/analysis_results/figure6_modeling/outputs/pre_fig7_checks/eddy_qc_rerun_manifest.csv" \
  "$SLURM_ARRAY_TASK_ID" 4
