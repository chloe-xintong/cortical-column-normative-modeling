#!/bin/bash
#SBATCH --job-name=noise-step6
#SBATCH --array=0-19
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=analysis_results/sampling_geometry_check/noise/slurm_%A_%a.out
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
SID=$(python -c "import pandas as pd;print(pd.read_csv('analysis_results/sampling_geometry_check/subjects_20.csv').subject_id[$SLURM_ARRAY_TASK_ID])")
python analysis_results/sampling_geometry_check/scripts/noise_smoothness.py --prepare "$SID"
