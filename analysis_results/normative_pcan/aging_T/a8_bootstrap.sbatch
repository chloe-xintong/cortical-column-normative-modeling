#!/usr/bin/env bash
#SBATCH --job-name=PCAN_A8
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-999%4
#SBATCH --output=analysis_results/normative_pcan/aging_T/a8_bootstrap/logs/%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/mpl_pcan_a8_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
for offset in 0 1; do
  draw=$((2 * SLURM_ARRAY_TASK_ID + offset))
  /home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.normative_pcan.aging_T.run_a8_bootstrap --draw "$draw"
done
