#!/bin/bash
#SBATCH --job-name=coord-val-native
#SBATCH --array=0-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=analysis_results/sampling_geometry_check/coordinate_validation/native_slurm_%A_%a.out
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
python analysis_results/sampling_geometry_check/scripts/run_coordinate_validation.py --unit "$SLURM_ARRAY_TASK_ID" --space native
