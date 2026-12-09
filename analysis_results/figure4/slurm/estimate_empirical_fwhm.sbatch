#!/usr/bin/env bash
#SBATCH --job-name=F4FWHM
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-29
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%A_%a.out
#SBATCH --error=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%A_%a.err

set -euo pipefail
PROJECT_DIR="/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis"
cd "$PROJECT_DIR"
mkdir -p logs/figure4
python analysis_results/figure4/scripts/audit_dwi_psf_basis.py empirical \
  --manifest manifests/figure4_coverage95_pass_313_subjects.csv \
  --inventory data_preparation/data_inventory/adrc_data_inventory_harmonized.csv \
  --output-dir analysis_results/figure4/audits/psf_basis \
  --n-subjects 30 --selection-index "$SLURM_ARRAY_TASK_ID" --threads 2
