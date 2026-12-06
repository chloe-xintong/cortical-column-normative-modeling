#!/bin/bash
#SBATCH --job-name=geom-metrics
#SBATCH --array=0-19
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=analysis_results/sampling_geometry_check/geometry_points/slurm_%A_%a.out
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
SID=$(python -c "import pandas as pd;print(pd.read_csv('analysis_results/sampling_geometry_check/subjects_20.csv').subject_id[$SLURM_ARRAY_TASK_ID])")
python analysis_results/sampling_geometry_check/scripts/geometry_metrics.py --subject "$SID"
