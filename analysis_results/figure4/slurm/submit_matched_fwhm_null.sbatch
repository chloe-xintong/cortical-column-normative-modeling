#!/usr/bin/env bash
#SBATCH --job-name=F4FWHMNull
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%A_%a.out
#SBATCH --error=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%A_%a.err
# Usage: PSF_FWHM_MM=1.5 sbatch --array=0-324 submit_matched_fwhm_null.sbatch
# Identical to the formal FWHM=0 run except --psf-fwhm-mm.
set -euo pipefail
PROJECT_DIR="/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis"
FORMAL="/mnt/newStor/paros/paros_WORK/xintong/results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15"
PSF_FWHM_MM="${PSF_FWHM_MM:?Set PSF_FWHM_MM}"
OUTPUT_ROOT="$FORMAL/acquisition_null_fwhm${PSF_FWHM_MM}_seedfix"
mkdir -p "$PROJECT_DIR/logs/figure4" "$OUTPUT_ROOT"
export PYTHONPATH="$PROJECT_DIR/analysis_results/figure4/scripts:$PROJECT_DIR:${PYTHONPATH:-}"
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python \
  "$PROJECT_DIR/analysis_results/figure4/scripts/compute_spatial_null.py" \
  --manifest "$PROJECT_DIR/manifests/figure4_valid_325_subjects.csv" \
  --index "$SLURM_ARRAY_TASK_ID" --pair-dir "$FORMAL/pairs" --output-root "$OUTPUT_ROOT" \
  --null-method acquisition_sampling --replicates 100 \
  --psf-fwhm-mm "$PSF_FWHM_MM" --match-laminar-statistics --no-preliminary --seed 20261020
