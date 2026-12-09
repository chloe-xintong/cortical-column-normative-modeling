#!/usr/bin/env bash
#SBATCH --job-name=PCAN_A8_Sum
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=analysis_results/normative_pcan/aging_T/a8_bootstrap/summary_%j.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/mpl_pcan_a8_summary_${SLURM_JOB_ID}
/home/apps/ubuntu-22.04/anaconda3/bin/python -m analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap
