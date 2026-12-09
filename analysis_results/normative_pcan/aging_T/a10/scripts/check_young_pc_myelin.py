"""Exploratory young PCA-N score map correlations, reusing A10 spatial spins."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from run_baseline import residual_rank, sphere_coords, spins


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    scores = pd.read_csv(REPO / 'analysis_results/figure6_modeling/pca_n_notebook/figures/data/FigS3_PCAN_scores_young_CN.csv')
    ref = pd.read_csv(HERE / 'extension_maps_nodes.csv')
    fig3 = pd.read_csv(HERE / 'baseline_node_maps.csv')
    assert np.array_equal(atlas.node_position, scores.node_position)
    assert np.array_equal(atlas.node_position, ref.node_position)
    assert np.array_equal(atlas.node_position, fig3.node_position)
    regions = atlas.region.to_numpy(str)
    names = np.unique(regions)
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region')
    assert np.array_equal(names, dk_atlas.region)
    node = pd.DataFrame({'region': regions, 'PC2': scores.PC2, 'PC3': scores.PC3,
                         't1w_t2w': ref.t1w_t2w, 'thickness': ref.young_thickness_mm,
                         'fig3_gradient': fig3.fig3_gradient})
    dk = node.groupby('region', sort=True).mean(numeric_only=True).reset_index()
    xyz, cen = sphere_coords(atlas, regions)
    rotations = [Rotation.random(random_state=np.random.default_rng(20261209+i)).as_matrix() for i in range(10000)]
    rows = []
    spin_cache = {}
    for level, data, coords, hemi in [('node', node, xyz, atlas.hemisphere.to_numpy(str)),
                                      ('dk', dk, cen, dk_atlas.hemisphere.to_numpy(str))]:
        for outcome, reference in [('PC2', 't1w_t2w'), ('PC3', 't1w_t2w'), ('PC2', 'fig3_gradient')]:
            x, y, th = [data[k].to_numpy(float) for k in (reference, outcome, 'thickness')]
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(th)
            key = (level, valid.tobytes())
            if key not in spin_cache:
                spin_cache[key] = spins(coords, hemi, valid, rotations)
            ix = spin_cache[key]
            x, y, th = x[valid], y[valid], th[valid]
            for version in ('raw', 'thickness_controlled'):
                if version == 'raw':
                    a, b = rankdata(x), rankdata(y)
                else:
                    a, b = residual_rank(x, th[:, None]), residual_rank(y, th[:, None])
                a, b = [(z-z.mean())/np.linalg.norm(z-z.mean()) for z in (a, b)]
                rho = float(a @ b)
                null = np.array([a[j] @ b for j in ix])
                p = (1 + np.count_nonzero(np.abs(null) >= abs(rho))) / (len(null)+1)
                rows.append(dict(level=level, outcome=outcome, reference=reference, version=version,
                                 rho=rho, spin_p=p, n_spatial_units=int(valid.sum()),
                                 n_unique_spins=len({tuple(j) for j in ix})))
            print(level, outcome, reference, flush=True)
    out = HERE / 'young_pc23_map_correlations.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
