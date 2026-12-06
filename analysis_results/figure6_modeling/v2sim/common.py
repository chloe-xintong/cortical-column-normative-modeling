"""V2 forward simulation: shared paths, cohort, geometry helpers (rules: V2_AMENDMENT_2026-12-06.md and earlier records).

Geometry is reused from analysis_results/csf_pve/scripts/sample_pve_depth.py: FAST PVE (conformed T1 grid) is
resampled to the DWI reference with the stored bbregister transform (order 1), then the stored O3 column coordinates
are replayed with linear interpolation.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'analysis_results/csf_pve/scripts'))
from sample_pve_depth import dwi_to_t1_voxel_matrix, resample_pve, sample_saved_columns  # noqa: E402,F401

FM = REPO / 'analysis_results/figure6_modeling'
OUT = FM / 'outputs/v2_simulation'
MANIFEST = REPO / 'analysis_results/csf_pve/outputs/subject_manifest_327.csv'
PRIMARY = REPO / 'analysis_results/csf_pve/primary_cn193_manifest.csv'
PVE = REPO / 'analysis_results/csf_pve/outputs/subjects'
PVE_SAMPLED = REPO / 'analysis_results/csf_pve/outputs/depth_pve/primary_cn193'
NODE_MASK = FM / 'outputs/depth_contrast_r9/node_mask.csv'
AFNI = Path('/home/apps/afni/abin')
B = 800.0
N_YOUNG = 37


def cohort():
    """Frozen 193-CN roster in cohort order (37 young first), joined to the processing manifest."""
    p = pd.read_csv(PRIMARY).sort_values('cohort_order').reset_index(drop=True)
    assert len(p) == 193 and np.array_equal(p.cohort_order, np.arange(193))
    m = pd.read_csv(MANIFEST, dtype={'subject_id': str}).set_index('subject_id')
    return p.join(m, on='subject_id', rsuffix='_m')


def nodes():
    """Template nodes in node_index order with the preregistered 4,517-node mask."""
    n = pd.read_csv(NODE_MASK).sort_values('node_index').reset_index(drop=True)
    assert len(n) == 4687 and n.in_mask.sum() == 4517
    return n


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_hash():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()


def diffusivities():
    return json.loads((OUT / 'tissue_diffusivities.json').read_text())


def kernels():
    return json.loads((OUT / 'kernel_calibration.json').read_text())
