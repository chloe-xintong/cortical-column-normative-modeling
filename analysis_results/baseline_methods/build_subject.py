"""Baseline features per participant (PLAN.md section 2): B1a DK thickness (aparc.stats ThickAvg), B1b ico4-node
thickness (?h.thickness -> fsaverage via mri_surf2surf, no smoothing), B2b volumetric DK mean MD (aparc+aseg on DWI grid).
Output: features/subjects/<id>.npz. Index = row of pre_common.cohort().
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AR = HERE.parent
sys.path.insert(0, str(AR / 'validation_pre_nm/task3/scripts'))
sys.path.insert(0, str(AR / 'figure6_modeling/v2sim'))
from pre_common import cohort, SOURCE  # noqa: E402
from common import cohort as v2cohort, dwi_to_t1_voxel_matrix, nodes  # noqa: E402

FS_HOME = '/home/apps/freesurfer'
OUT = HERE / 'features/subjects'


def dk_order():
    p = pd.read_csv(SOURCE / 'parcel_order.csv')
    p = p[p.scale.eq('DK')].sort_values('region_index')
    assert len(p) == 68 and p.hemisphere.iloc[:34].eq('lh').all() and p.hemisphere.iloc[34:].eq('rh').all()
    return p


def lut():
    t = {}
    for line in open(f'{FS_HOME}/FreeSurferColorLUT.txt'):
        s = line.split()
        if len(s) >= 2 and s[0].isdigit():
            t[s[1]] = int(s[0])
    return t


def run(i):
    c = cohort()
    sid = c.subject_id.iloc[i]
    row = v2cohort().set_index('subject_id').loc[sid]
    fsdir = Path(row.freesurfer_subject_dir)
    dk = dk_order()
    # B1a
    thick_dk = np.full(68, np.nan)
    for h in ('lh', 'rh'):
        st = {}
        for line in open(fsdir / f'stats/{h}.aparc.stats'):
            if line.startswith('#') or not line.strip():
                continue
            s = line.split()
            st[s[0]] = float(s[4])                                  # StructName NumVert SurfArea GrayVol ThickAvg
        for k, r in enumerate(dk.itertuples()):
            if r.hemisphere == h and r.name in st:
                thick_dk[k] = st[r.name]
    # B1b
    nd = nodes()
    thick_node = np.full(len(nd), np.nan)
    env = dict(os.environ, FREESURFER_HOME=FS_HOME, PATH=f'{FS_HOME}/bin:' + os.environ['PATH'])
    with tempfile.TemporaryDirectory() as td:
        sd = Path(td)
        os.symlink(fsdir, sd / sid)
        os.symlink(f'{FS_HOME}/subjects/fsaverage', sd / 'fsaverage')
        env['SUBJECTS_DIR'] = str(sd)
        for h in ('lh', 'rh'):
            out = sd / f'{h}.thickness.fsaverage.mgz'
            subprocess.run(['mri_surf2surf', '--srcsubject', sid, '--trgsubject', 'fsaverage', '--hemi', h,
                            '--sval', str(fsdir / f'surf/{h}.thickness'), '--tval', str(out)],
                           check=True, env=env, stdout=subprocess.DEVNULL)
            v = np.asarray(nib.load(str(out)).dataobj).ravel()
            ix = np.flatnonzero(nd.hemisphere.eq(h).to_numpy())
            thick_node[ix] = v[nd.fsaverage_vertex_id.to_numpy(int)[ix]]
    md_col = np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')[c.source_row_index.iloc[i]].reshape(-1, 21)
    thick_node[~np.isfinite(md_col).any(1)] = np.nan                 # same node exclusions as MD
    # B2b
    t = lut()
    matrix, shape = dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path), Path(row.md_image))
    md = np.asarray(nib.load(str(row.md_image)).dataobj, float)
    assert md.shape[:3] == tuple(shape)
    lab = np.asarray(nib.load(str(fsdir / 'mri/aparc+aseg.mgz')).dataobj).astype(np.int32)
    assert lab.shape == nib.load(str(row.t1_nu)).shape[:3]
    grid = np.indices(shape).reshape(3, -1).T.astype(float)
    ijk = np.rint(grid @ matrix[:3, :3].T + matrix[:3, 3]).astype(int)
    inb = ((ijk >= 0) & (ijk < np.array(lab.shape))).all(1)
    vl = np.zeros(len(grid), np.int32)
    vl[inb] = lab[tuple(ijk[inb].T)]
    mdv = md.reshape(-1)
    vol_dk, nvox = np.full(68, np.nan), np.zeros(68, int)
    for k, r in enumerate(dk.itertuples()):
        code = t[f'ctx-{r.hemisphere}-{r.name}']
        assert code == (1000 if r.hemisphere == 'lh' else 2000) + r.label, (r.name, code)
        sel = (vl == code) & np.isfinite(mdv) & (mdv > 0)
        nvox[k] = sel.sum()
        if nvox[k]:
            vol_dk[k] = np.log(mdv[sel].mean())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'{sid}.npz', thick_dk=thick_dk, thick_node=thick_node.astype(np.float32),
                        md_vol_dk=vol_dk, md_vol_nvox=nvox)
    print(sid, 'thick_dk nan', int(np.isnan(thick_dk).sum()), 'node nan', int(np.isnan(thick_node).sum()),
          'vol nvox min', int(nvox.min()), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, required=True)
    run(ap.parse_args().index)
