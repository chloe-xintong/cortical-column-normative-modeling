#!/usr/bin/env bash
#SBATCH --job-name=F4FWHMB0Sum
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%j.out
#SBATCH --error=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%j.err
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
PY=/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python
R=/mnt/newStor/paros/paros_WORK/xintong/results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15
OUT=$R/acquisition_null_matched_fwhm_b0/cohort
conds=""
for f in 0 1 1.5 1.69 2 2.12 2.5 3 4 5 6; do
  n=$(find "$R/acquisition_null_fwhm${f}_seedfix/subjects" -name completion.json | wc -l)
  [ "$n" -eq 325 ] || { echo "FWHM $f incomplete: $n/325" >&2; exit 1; }
  conds="$conds --condition $f=$R/acquisition_null_fwhm${f}_seedfix"
done
$PY analysis_results/figure4/scripts/validate_acquisition_sampling_null.py $conds \
  --manifest manifests/figure4_valid_325_subjects.csv --output-dir "$OUT"
$PY analysis_results/figure4/scripts/evaluate_matched_fwhm_decision.py \
  --cohort-dir "$OUT" \
  --matched-json analysis_results/figure4/audits/psf_basis/matched_fwhm.json \
  --output-dir "$OUT"
$PY analysis_results/figure4/scripts/evaluate_matched_fwhm_decision.py \
  --cohort-dir "$OUT" \
  --matched-json analysis_results/figure4/audits/psf_basis/b0_fwhm.json \
  --output-dir "$OUT/b0_sensitivity"
