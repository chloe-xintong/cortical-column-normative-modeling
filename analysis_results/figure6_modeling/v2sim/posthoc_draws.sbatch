#!/usr/bin/env bash
#SBATCH --job-name=V2_ph_d
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-199%40
#SBATCH --output=analysis_results/figure6_modeling/outputs/v2_simulation/posthoc/logs/%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/v2sim
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
for offset in $(seq 0 9); do
  /home/apps/ubuntu-22.04/anaconda3/bin/python posthoc.py --stage draw --draw $((10 * SLURM_ARRAY_TASK_ID + offset))
done
