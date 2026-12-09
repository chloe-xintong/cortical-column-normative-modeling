#!/usr/bin/env bash
#SBATCH --job-name=A8_agescale
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-39
#SBATCH --output=analysis_results/normative_pcan/aging_T/age_scale/logs/%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.normative_pcan.aging_T.age_scale_bootstrap \
  --draw $((50 * SLURM_ARRAY_TASK_ID)) --count 50
