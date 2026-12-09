#!/usr/bin/env bash
#SBATCH --job-name=MDreprExpanded
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-19%4
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/representation_step1/outputs/expanded_slurm_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/representation_step1/scripts/run_analysis.py \
  --repeat "$SLURM_ARRAY_TASK_ID" --alpha-log10-min -6 --alpha-log10-max 8 --alpha-count 29 \
  --output-dir analysis_results/representation_step1/outputs/ridge_expanded \
  --config analysis_results/representation_step1/config_expanded.json
