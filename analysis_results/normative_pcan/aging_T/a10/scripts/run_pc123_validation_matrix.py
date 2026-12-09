"""Post-hoc 3 x 3 young PCA-N component validation matrix, 10k A10 spins."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
OUT = HERE / 'pc123_validation_matrix'
sys.path.insert(0, str(REPO))
from run_baseline import omnibus, residual_rank, sphere_coords, spins
from run_sensitivity import residualize

N_SPIN = 10000
COMPONENTS = ('PC1', 'PC2', 'PC3')


def corr_spin(x, y, th, spun, controlled=False):
    if controlled:
        a, b = residual_rank(x, th[:, None]), residual_rank(y, th[:, None])
    else:
        a, b = rankdata(x), rankdata(y)
    a, b = [(z-z.mean())/np.linalg.norm(z-z.mean()) for z in (a, b)]
    obs = float(a @ b)
    null = np.array([a[ix] @ b for ix in spun])
    return obs, (1 + int(np.count_nonzero(np.abs(null) >= abs(obs))))/(len(spun)+1)


def mesulam_spin(labels, y, spun):
    yy = y
    _, code = np.unique(labels, return_inverse=True)
    groups = int(code.max())+1
    def statistic(lab):
        counts = np.bincount(lab, minlength=groups)
        means = np.bincount(lab, weights=yy, minlength=groups)/counts
        return float(np.sum(counts*(means-yy.mean())**2)/(groups-1))
    obs = statistic(code)
    null = np.array([statistic(code[ix]) for ix in spun])
    med = np.median(null)
    p = (1 + int(np.count_nonzero(np.abs(null-med) >= abs(obs-med))))/(len(spun)+1)
    return obs, p


def main():
    OUT.mkdir(exist_ok=True)
    atlas = pd.read_csv(HERE/'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE/'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    scores = pd.read_csv(REPO/'analysis_results/figure6_modeling/pca_n_notebook/figures/data/FigS3_PCAN_scores_young_CN.csv')
    refs = pd.read_csv(HERE/'extension_maps_nodes.csv')
    assert np.array_equal(scores.node_position, atlas.node_position)
    assert np.array_equal(refs.node_position, atlas.node_position)
    regions = atlas.region.to_numpy(str)
    names = dk_atlas.region.to_numpy(str)
    assert np.array_equal(names, np.unique(regions))
    node = scores[['PC1', 'PC2', 'PC3']].copy()
    node['t1w_t2w'] = refs.t1w_t2w
    node['thickness'] = refs.young_thickness_mm
    node['mesulam'] = atlas.mesulam_level
    dk = node.assign(region=regions).groupby('region', sort=True).mean(numeric_only=True).reset_index()
    dk['mesulam'] = dk_atlas.mesulam_level
    xyz, cen = sphere_coords(atlas, regions)
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209+i)).as_matrix() for i in range(N_SPIN)]
    reused = pd.read_csv(HERE/'amendment5_pc_validation/extension_results.csv')
    rows = []
    for level, tab, coords, hemi in [('node', node, xyz, atlas.hemisphere.to_numpy(str)),
                                      ('dk', dk, cen, dk_atlas.hemisphere.to_numpy(str))]:
        th = tab.thickness.to_numpy(float)
        for reference in ('t1w_t2w', 'mesulam', 'thickness'):
            for component in COMPONENTS:
                y = tab[component].to_numpy(float)
                if reference == 'mesulam':
                    x = tab.mesulam.to_numpy(object)
                    valid = pd.notna(x) & (x != 'mixed') & np.isfinite(y) & np.isfinite(th)
                else:
                    x = tab[reference].to_numpy(float)
                    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(th)
                # Identical masks across the three components for this reference.
                if component == 'PC1':
                    spun = spins(coords, hemi, valid, rotations)
                    unique = len({tuple(ix) for ix in spun})
                else:
                    assert np.array_equal(valid, first_valid)
                if component == 'PC1':
                    first_valid = valid.copy()
                versions = ('raw', 'thickness_controlled') if reference != 'thickness' else ('raw',)
                for version in versions:
                    controlled = version == 'thickness_controlled'
                    source = 'computed'
                    if reference == 't1w_t2w' and component in ('PC2', 'PC3'):
                        old = reused[(reused.level == level) & (reused.outcome == component) &
                                     (reused.reference_map == 't1w_t2w') & (reused.version == version)]
                        assert len(old) == 1 and old.iloc[0].n_spatial_units == valid.sum()
                        obs, p = float(old.iloc[0].rho), float(old.iloc[0].spin_p)
                        source = 'reused A5 10k'
                    elif reference == 'mesulam':
                        # A10 S1 residualizes over the full map before the atlas mask.
                        yy = residualize(y, th)[valid] if controlled else y[valid]
                        obs, p = mesulam_spin(x[valid], yy, spun)
                    else:
                        obs, p = corr_spin(x[valid], y[valid], th[valid], spun, controlled)
                    rows.append(dict(component=component, reference=reference, level=level, version=version,
                                     statistic='omnibus_mean_square' if reference == 'mesulam' else 'spearman_rho',
                                     estimate=obs, spin_p=p, n_spatial_units=int(valid.sum()),
                                     n_unique_spins=unique, source=source))
            print(level, reference, 'done', flush=True)
    result = pd.DataFrame(rows)
    assert len(result) == 30 and result.spin_p.notna().all()
    result['q_BH30_posthoc'] = multipletests(result.spin_p, method='fdr_bh')[1]
    result.to_csv(OUT/'pc123_matrix_long.csv', index=False)
    (OUT/'metadata.json').write_text(json.dumps(dict(status='post hoc', n_young=37, spins=N_SPIN,
        spin_seed='20261209 + i', bh_family='30 tests: 3 components x 2 levels x (T1w/T2w raw+partial, Mesulam raw+S1, thickness raw)',
        t1_partial='residual-rank Spearman with young-CN mean local thickness',
        mesulam_partial='A10 S1: linearly residualize outcome map on young-CN mean thickness; omnibus spin rotates labels',
        score_source='figure6_modeling/pca_n_notebook/figures/data/FigS3_PCAN_scores_young_CN.csv'), indent=2)+'\n')
    labels = {'t1w_t2w':'T1w/T2w', 'mesulam':'Mesulam', 'thickness':'Young mean thickness'}
    lines = ['# Young PCA-N component validation matrix (post hoc)', '',
             'Each cell gives node (N) and DK (D) results as estimate / two-sided spin p / BH q. For T1w/T2w and Mesulam, `adj` is the A10 thickness-controlled version. BH is calculated once across these 30 tests only. Mesulam estimates are weighted between-class mean squares; the other estimates are Spearman ρ. PC2/PC3 T1w/T2w estimates and 10,000-spin p values are reused from Amendment 5.', '',
             '| Component | T1w/T2w | Mesulam | Young mean thickness |', '|---|---|---|---|']
    for comp in COMPONENTS:
        cells = []
        for ref in labels:
            parts = []
            for lvl in ('node', 'dk'):
                for ver in ('raw', 'thickness_controlled') if ref != 'thickness' else ('raw',):
                    row = result[(result.component == comp) & (result.reference == ref) &
                                 (result.level == lvl) & (result.version == ver)].iloc[0]
                    tag = ('N' if lvl == 'node' else 'D') + (' adj' if ver != 'raw' else '')
                    parts.append(f'{tag}: {row.estimate:.3f} / {row.spin_p:.4f} / {row.q_BH30_posthoc:.4f}')
            cells.append('<br>'.join(parts))
        lines.append(f'| {comp} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Full precision, masks, unique spins, and reuse provenance are in `pc123_matrix_long.csv`.', '']
    (OUT/'RESULTS.md').write_text('\n'.join(lines))
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
