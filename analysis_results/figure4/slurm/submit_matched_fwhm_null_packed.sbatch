#!/usr/bin/env bash
#SBATCH --job-name=F4FWHMPack
#SBATCH --partition=normal
#SBATCH --cpus-per-task=12
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%A_%a.out
#SBATCH --error=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/logs/figure4/%x_%A_%a.err
# Cluster allows 24 jobs/node (OverSubscribe=FORCE:24), so each job runs
# PACK subjects concurrently with 4 BLAS threads each. Same arguments as
# submit_matched_fwhm_null.sbatch; subjects with completion.json are skipped.
# Usage: PSF_FWHM_MM=2.12 PACK=3 sbatch --array=0-108 submit_matched_fwhm_null_packed.sbatch
set -euo pipefail
PROJECT_DIR="/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis"
FORMAL="/mnt/newStor/paros/paros_WORK/xintong/results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15"
PSF_FWHM_MM="${PSF_FWHM_MM:?Set PSF_FWHM_MM}"; PACK="${PACK:-3}"
OUTPUT_ROOT="$FORMAL/acquisition_null_fwhm${PSF_FWHM_MM}_seedfix"
MANIFEST="$PROJECT_DIR/manifests/figure4_valid_325_subjects.csv"
export PYTHONPATH="$PROJECT_DIR/analysis_results/figure4/scripts:$PROJECT_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p "$OUTPUT_ROOT"
mapfile -t IDS < <(tail -n +2 "$MANIFEST" | cut -d, -f1)
pids=(); status=0
for ((k=0; k<PACK; k++)); do
  i=$((SLURM_ARRAY_TASK_ID*PACK + k)); [ "$i" -ge "${#IDS[@]}" ] && break
  sid=${IDS[$i]}; sid=${sid//\"/}
  [ -f "$OUTPUT_ROOT/subjects/$sid/completion.json" ] && { echo "skip $i $sid"; continue; }
  /home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python \
    "$PROJECT_DIR/analysis_results/figure4/scripts/compute_spatial_null.py" \
    --manifest "$MANIFEST" --index "$i" --pair-dir "$FORMAL/pairs" --output-root "$OUTPUT_ROOT" \
    --null-method acquisition_sampling --replicates 100 \
    --psf-fwhm-mm "$PSF_FWHM_MM" --match-laminar-statistics --no-preliminary --seed 20261020 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
