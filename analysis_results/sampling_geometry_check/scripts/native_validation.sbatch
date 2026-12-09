#!/bin/bash
#SBATCH --job-name=o2-native-validate
#SBATCH --partition=normal
#SBATCH --array=0-3
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=analysis_results/sampling_geometry_check/native_validation/slurm_%A_%a.log

set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python \
  analysis_results/sampling_geometry_check/scripts/run_native_validation.py --unit "$SLURM_ARRAY_TASK_ID"
