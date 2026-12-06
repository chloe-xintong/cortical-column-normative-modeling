#!/usr/bin/env bash
#SBATCH --job-name=EqualDim
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-199%24
#SBATCH --output=analysis_results/equal_dim/logs/%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
/home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/equal_dim/run_equal_dim.py --task "$SLURM_ARRAY_TASK_ID"
