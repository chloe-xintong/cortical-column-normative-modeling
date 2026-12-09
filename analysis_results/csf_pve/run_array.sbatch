#!/usr/bin/env bash
#SBATCH --job-name=CSF_FAST
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-326%16
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/csf_pve/outputs/slurm_%A_%a.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export FSLDIR=/home/apps/fsl/6.0.7.6
export FSLOUTPUTTYPE=NIFTI_GZ
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${CSF_REQUIRE_PILOT:-0}" == 1 ]]; then
  /home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python - <<'PY'
import json
from pathlib import Path
metadata=json.loads(Path('analysis_results/csf_pve/outputs/subjects/D0007/fast_metadata.json').read_text())
assert metadata['status']=='complete'
assert metadata['t1_class_intensity_order_csf_gm_wm']
assert metadata['max_abs_pve_sum_minus_one_in_t1_support']<1e-3
assert metadata['n_pve_nonzero_outside_t1_support']==0
print('FAST compute-node pilot numerical QC passed.',flush=True)
PY
fi
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/csf_pve/scripts/run_subject.py --index "$SLURM_ARRAY_TASK_ID" --stage "${CSF_STAGE:-all}"
