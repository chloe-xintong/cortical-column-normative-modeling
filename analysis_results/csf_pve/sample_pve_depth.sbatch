#!/usr/bin/env bash
#SBATCH --job-name=PVE_Depth
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-192%16
#SBATCH --output=analysis_results/csf_pve/outputs/depth_pve/slurm_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source_index=$(/home/apps/ubuntu-22.04/anaconda3/bin/python -c 'import pandas as pd,sys; print(pd.read_csv("analysis_results/csf_pve/primary_cn193_manifest.csv").iloc[int(sys.argv[1])].source_index)' "$SLURM_ARRAY_TASK_ID")
/home/apps/ubuntu-22.04/anaconda3/bin/python analysis_results/csf_pve/scripts/sample_pve_depth.py --index "$source_index"
