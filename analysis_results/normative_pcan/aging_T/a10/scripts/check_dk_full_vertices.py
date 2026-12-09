"""QC only: full-fsaverage DK vote, including Mesulam mixed rule."""
from pathlib import Path
import sys

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_economo_surface import full_map  # noqa: E402

FS = Path('/home/apps/freesurfer/subjects/fsaverage')
SRC = HERE / 'source'
ECON = {1: 'agranular', 2: 'frontal', 3: 'parietal', 4: 'polar', 5: 'granular'}
MES = {1: 'paralimbic', 2: 'heteromodal', 3: 'unimodal', 4: 'idiotypic'}


def main():
    econ = np.loadtxt(SRC / 'economo_koskinas_fsa5.csv', delimiter=',').astype(int)
    mes = np.loadtxt(SRC / 'mesulam_conte69.csv', delimiter=',').astype(int)
    rows = []
    for hemi, H, offset in [('lh', 'L', 0), ('rh', 'R', 1)]:
        ev = full_map(hemi, econ[offset * 10242:(offset + 1) * 10242])
        sph = nib.load(SRC / f'tpl-fsLR_space-fsaverage_den-32k_hemi-{H}_sphere.surf.gii').agg_data('pointset')
        full, _ = fs.read_geometry(str(FS / 'surf' / f'{hemi}.sphere.reg'))
        u = lambda x: x / np.linalg.norm(x, axis=1)[:, None]
        _, ix = cKDTree(u(sph)).query(u(full))
        mv = mes[offset * 32492 + ix]
        labels, _, names = fs.read_annot(str(FS / 'label' / f'{hemi}.aparc.annot'))
        cortex = np.zeros(len(labels), bool)
        cortex[fs.read_label(str(FS / 'label' / f'{hemi}.cortex.label'))] = True
        for code, name in enumerate(names):
            region = name.decode()
            if region not in pd.read_csv(HERE / 'atlas_nodes_step1_partial.csv').dk_label_name.unique():
                continue
            sel = (labels == code) & cortex
            row = {'region': hemi + '_' + region, 'n_vertices': int(sel.sum())}
            for prefix, arr, types in [('economo', ev, ECON), ('mesulam', mv, MES)]:
                valid = arr[sel]
                valid = valid[np.isin(valid, list(types))]
                counts = pd.Series(valid).value_counts()
                row[prefix + '_n_mapped'] = len(valid)
                for k, typ in types.items():
                    row[prefix + '_' + typ + '_n'] = int((valid == k).sum())
                if len(counts):
                    top = int(counts.index[0])
                    gap = (counts.iloc[0] - (counts.iloc[1] if len(counts) > 1 else 0)) / len(valid)
                    row[prefix + '_top'] = types[top]
                    row[prefix + '_top_fraction'] = counts.iloc[0] / len(valid)
                    row[prefix + '_runnerup_gap'] = gap
                    row[prefix + '_class'] = 'mixed' if prefix == 'mesulam' and gap < .05 else types[top]
                else:
                    row[prefix + '_top'] = row[prefix + '_class'] = ''
                    row[prefix + '_top_fraction'] = row[prefix + '_runnerup_gap'] = np.nan
            rows.append(row)
    out = pd.DataFrame(rows).sort_values('region')
    assert len(out) == 68
    out.to_csv(HERE / 'dk_full_vertex_vote_qc.csv', index=False)
    print('Mesulam mixed:', out.loc[out.mesulam_class.eq('mixed'), 'region'].tolist())
    print(out.loc[out.region.str.contains('postcentral|parahippocampal'),
                  ['region', 'economo_class', 'economo_granular_n', 'economo_frontal_n', 'economo_parietal_n',
                   'mesulam_class', 'mesulam_top_fraction', 'mesulam_runnerup_gap']].to_string(index=False))


if __name__ == '__main__':
    main()
