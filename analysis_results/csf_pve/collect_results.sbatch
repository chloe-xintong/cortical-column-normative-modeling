#!/usr/bin/env bash
#SBATCH --job-name=CSF_collect
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis/analysis_results/csf_pve/outputs/collect_%j.log
set -euo pipefail
cd /mnt/newStor/paros/paros_WORK/xintong/code/cortical_trajectory_analysis
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python analysis_results/csf_pve/scripts/summarize.py --allow-incomplete
/home/xintong/.conda/envs/cortical_trajectory_analysis/bin/python - <<'PY'
import json
import pandas as pd
from pathlib import Path
root=Path('analysis_results/csf_pve/outputs/summary')
metadata=json.loads((root/'run_metadata.json').read_text())
assert metadata['boundary_complete']==327, 'Some boundary audits failed; inspect subject_status_327.csv'
assert metadata['fast_complete']==327, 'Some FAST runs failed; inspect subject_status_327.csv'
quality=pd.read_csv(root/'fast_pve_quality.csv')
assert quality.pve_qc_pass.all(), 'FAST numeric QC warnings; inspect fast_pve_quality.csv'
print('All 327 boundary audits and FAST segmentations complete; no CSF column sampling performed.')
PY
