#!/usr/bin/env bash
# Usage: sbatch --export=STAGE=null analysis_results/figure6_modeling/v2sim/simulate.sbatch   (STAGE=null|formal)
#SBATCH --job-name=V2_sim
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-192%24
#SBATCH --output=analysis_results/figure6_modeling/outputs/v2_simulation/logs/slurm_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/figure6_modeling/v2sim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python simulate.py --stage "$STAGE" --index "$SLURM_ARRAY_TASK_ID"
