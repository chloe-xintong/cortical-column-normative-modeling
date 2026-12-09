"""A10 Step 1 only: map atlas labels and BigBrain layer-IV share to A8 nodes/DK."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import task6  # noqa: E402

SRC = HERE / 'source'
FS = Path('/home/apps/freesurfer/subjects/fsaverage/surf')
ECON = {1: 'agranular', 2: 'frontal', 3: 'parietal', 4: 'polar', 5: 'granular'}
MES = {1: 'paralimbic', 2: 'heteromodal', 3: 'unimodal', 4: 'idiotypic'}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    pos = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/task6_r7/t_layer/positions.csv')
    pos = pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    assert len(pos) == 4687 and np.array_equal(pos.node_position, np.arange(4687))
    economo = np.loadtxt(SRC / 'economo_koskinas_fsa5.csv', delimiter=',').astype(int)
    mesulam = np.loadtxt(SRC / 'mesulam_conte69.csv', delimiter=',').astype(int)
    assert economo.shape == (2 * 10242,) and mesulam.shape == (2 * 32492,)
    assert set(np.unique(economo)) == set(range(6)) and set(np.unique(mesulam)) == set(range(5))
    table = pos[['node_position', 'hemisphere', 'ico_node_id', 'fsaverage_vertex_id', 'dk_label_name']].copy()
    table['region'] = table.hemisphere + '_' + table.dk_label_name
    table['economo_code'] = 0
    table['mesulam_code'] = 0
    table['layer_iv_fraction'] = np.nan
    table['template_sulc'] = np.nan
    table['mesulam_sphere_distance'] = np.nan
    for h, H, idx in [('lh', 'L', 0), ('rh', 'R', 1)]:
        rows = np.flatnonzero(table.hemisphere.eq(h))
        vid = table.fsaverage_vertex_id.to_numpy(int)[rows]
        assert np.all((vid >= 0) & (vid < 163842))
        # fsaverage5 sphere is vertex-identical to the first 10,242 fsaverage vertices.
        fs5, _ = fs.read_geometry('/home/apps/freesurfer/subjects/fsaverage5/surf/' + h + '.sphere.reg')
        full, _ = fs.read_geometry(str(FS / f'{h}.sphere.reg'))
        assert np.array_equal(fs5, full[:10242])
        fsa_unit = full[vid] / np.linalg.norm(full[vid], axis=1)[:, None]
        fsa5_unit = fs5 / np.linalg.norm(fs5, axis=1)[:, None]
        dist_e, nearest = cKDTree(fsa5_unit).query(fsa_unit)
        assert np.all(nearest[vid < 10242] == vid[vid < 10242])
        table.loc[rows, 'economo_code'] = economo[idx * 10242 + nearest]
        sph = nib.load(SRC / f'tpl-fsLR_space-fsaverage_den-32k_hemi-{H}_sphere.surf.gii').agg_data('pointset')
        sph_unit = sph / np.linalg.norm(sph, axis=1)[:, None]
        dist_m, nearest_m = cKDTree(sph_unit).query(fsa_unit)
        table.loc[rows, 'mesulam_code'] = mesulam[idx * 32492 + nearest_m]
        table.loc[rows, 'mesulam_sphere_distance'] = dist_m
        layers = np.column_stack([nib.load(SRC / f'tpl-fsaverage_hemi-{H}_den-164k_desc-layer{k}.shape.gii').agg_data()
                                  for k in range(1, 7)])
        assert layers.shape == (163842, 6)
        layer = layers[vid]
        total = np.sum(layer, axis=1)
        good = np.isfinite(layer).all(axis=1) & np.all(layer >= 0, axis=1) & (total > 0)
        fraction = np.full(len(rows), np.nan)
        fraction[good] = layer[good, 3] / total[good]
        assert np.nanmin(fraction) >= 0 and np.nanmax(fraction) <= 1
        table.loc[rows, 'layer_iv_fraction'] = fraction
        sulc = fs.read_morph_data(str(FS / f'{h}.sulc'))
        table.loc[rows, 'template_sulc'] = sulc[vid]
    table['economo_type'] = table.economo_code.map(ECON)
    table['mesulam_level'] = table.mesulam_code.map(MES)
    assert table[['node_position', 'region']].notna().all().all()
    # Mean local thickness from the same 193 CN cohort as A8; no outcome is loaded or compared.
    cohort = task6.load(False)
    assert np.array_equal(cohort['metadata'].fsaverage_vertex_id.to_numpy(), table.fsaverage_vertex_id.to_numpy())
    table['mean_local_thickness_mm'] = np.nanmean(cohort['x_t'][:, :, 2], axis=0)
    del cohort
    excluded = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/v2_simulation/excluded_170_nodes.csv')
    assert len(excluded) == 170
    table['in_170_exclusion'] = table.node_position.isin(excluded.node_index)
    assert table.in_170_exclusion.sum() == 170
    # Keep an audit artifact until all required spatial spot checks pass.
    table.to_csv(HERE / 'atlas_nodes_step1_partial.csv', index=False)
    full_vote = pd.read_csv(HERE / 'dk_full_vertex_vote_qc.csv').set_index('region')
    assert len(full_vote) == 68
    dk = []
    for region, g in table.groupby('region', sort=True):
        row = {'region': region, 'hemisphere': g.hemisphere.iloc[0], 'dk_label_name': g.dk_label_name.iloc[0],
               'n_nodes': len(g)}
        for name, labels in [('economo', ECON)]:
            valid = g[f'{name}_code'].loc[g[f'{name}_code'].isin(labels)]
            if len(valid):
                counts = valid.value_counts()
                # If there is a tie, fail rather than silently choose a class.
                assert len(counts) == 1 or counts.iloc[0] > counts.iloc[1], (region, name, counts.to_dict())
                code = int(counts.index[0])
                row[f'{name}_code'] = code
                row[f'{name}_{"type" if name == "economo" else "level"}'] = labels[code]
                row[f'{name}_majority_fraction'] = counts.iloc[0] / len(valid)
                row[f'{name}_n_mapped'] = len(valid)
            else:
                row[f'{name}_code'] = np.nan
                row[f'{name}_{"type" if name == "economo" else "level"}'] = ''
                row[f'{name}_majority_fraction'] = np.nan
                row[f'{name}_n_mapped'] = 0
        full = full_vote.loc[region]
        row['mesulam_level'] = full.mesulam_class
        row['mesulam_majority_fraction'] = full.mesulam_top_fraction
        row['mesulam_runnerup_gap'] = full.mesulam_runnerup_gap
        row['mesulam_n_mapped'] = int(full.mesulam_n_mapped)
        row['mesulam_mixed'] = bool(full.mesulam_class == 'mixed')
        row['mesulam_code'] = (next((k for k, v in MES.items() if v == full.mesulam_class), np.nan)
                               if full.mesulam_class != 'mixed' else np.nan)
        row['layer_iv_fraction_mean'] = g.layer_iv_fraction.mean()
        row['layer_iv_n_mapped'] = g.layer_iv_fraction.notna().sum()
        dk.append(row)
    dk = pd.DataFrame(dk)
    assert len(dk) == 68
    # The user-required postcentral criterion is checked on the full fsaverage vertices.
    for region in ('lh_postcentral', 'rh_postcentral'):
        full = full_vote.loc[region]
        assert full.economo_granular_n / full.economo_n_mapped >= .30, region
    table.to_csv(HERE / 'atlas_nodes.csv', index=False)
    dk.to_csv(HERE / 'atlas_dk68.csv', index=False)
    def counts(col):
        return {str(k): int(v) for k, v in table[col].value_counts(dropna=False).items()}
    qc = {
        'n_nodes': len(table), 'n_dk_regions': len(dk),
        'economo_node_counts': counts('economo_type'), 'mesulam_node_counts': counts('mesulam_level'),
        'unmapped': {'economo': int(table.economo_type.isna().sum()),
                     'mesulam': int(table.mesulam_level.isna().sum()),
                     'layer_iv': int(table.layer_iv_fraction.isna().sum())},
        'excluded_overlap': {'economo_unmapped': int((table.in_170_exclusion & table.economo_type.isna()).sum()),
                             'mesulam_unmapped': int((table.in_170_exclusion & table.mesulam_level.isna()).sum()),
                             'layer_iv_unmapped': int((table.in_170_exclusion & table.layer_iv_fraction.isna()).sum())},
        'layer_iv_distribution': table.layer_iv_fraction.describe(percentiles=[.05, .25, .5, .75, .95]).to_dict(),
        'layer_iv_spearman_thickness': spearmanr(table.layer_iv_fraction, table.mean_local_thickness_mm, nan_policy='omit').statistic,
        'layer_iv_spearman_sulc': spearmanr(table.layer_iv_fraction, table.template_sulc, nan_policy='omit').statistic,
        'mesulam_sphere_distance': table.mesulam_sphere_distance.describe(percentiles=[.5, .95, .99]).to_dict(),
        'spot_checks': dk.loc[dk.dk_label_name.isin(['precentral', 'pericalcarine', 'transversetemporal', 'postcentral',
                                                     'caudalanteriorcingulate', 'rostralanteriorcingulate',
                                                     'posteriorcingulate', 'isthmuscingulate', 'insula']),
                              ['region', 'economo_type', 'economo_majority_fraction', 'mesulam_level',
                               'mesulam_majority_fraction', 'layer_iv_fraction_mean']].to_dict('records'),
        'source_md5': {p.name: md5(p) for p in sorted(SRC.iterdir()) if p.is_file()},
    }
    (HERE / 'mapping_qc_data.json').write_text(json.dumps(qc, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: qc[k] for k in ('economo_node_counts', 'mesulam_node_counts', 'unmapped', 'excluded_overlap',
                                        'layer_iv_distribution', 'layer_iv_spearman_thickness', 'layer_iv_spearman_sulc')}, indent=2))
    print(dk.loc[dk.dk_label_name.isin(['precentral', 'pericalcarine', 'transversetemporal', 'postcentral',
                                       'posteriorcingulate', 'insula']),
                 ['region', 'economo_type', 'mesulam_level', 'layer_iv_fraction_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
