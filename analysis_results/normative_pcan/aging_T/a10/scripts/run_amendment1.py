"""A10 amendment 1 (post hoc): pairwise class spin tests and DK leave-one-out for layer-IV rho. Writes into a10/."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'scripts'))
import run_baseline as rb  # noqa: E402


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    node = pd.read_csv(HERE / 'baseline_node_maps.csv')
    dkm = pd.read_csv(HERE / 'baseline_dk_maps.csv')
    assert np.array_equal(node.node_position, atlas.node_position) and np.array_equal(dkm.region, dk_atlas.region)
    regions = atlas.region.to_numpy(str)
    xyz, cen = rb.sphere_coords(atlas, regions)
    rot = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix() for i in range(rb.N_SPIN)]
    # subject-bootstrap draws of the depth contrast (same indices as Step 2)
    import run_baseline  # noqa
    from analysis_results.figure6_modeling import v4z
    c = v4z.cohort(False); young = np.flatnonzero(~c['older'])
    prof = c['y'][young].astype(float); prof[~np.isfinite(prof).all(axis=2)] = np.nan
    dc = (np.nanmean(prof[:, :, 4:8], 2) - np.nanmean(prof[:, :, 13:17], 2)) * 1000
    idx = np.load(HERE / 'baseline_bootstrap_indices.npz')['indices']
    names = np.unique(regions)
    bn = np.stack([np.nanmean(dc[ix], 0) for ix in idx])
    bd = np.stack([[np.nanmean(b[regions == r]) for r in names] for b in bn])
    assert np.allclose(np.nanmean(dc, 0), node.depth_contrast, equal_nan=True)
    rows = []
    for level, tab, y, boots, coords in [('node', atlas, node.depth_contrast.to_numpy(), bn, xyz),
                                         ('dk', dk_atlas, dkm.depth_contrast.to_numpy(), bd, cen)]:
        hem = tab.hemisphere.to_numpy(str)
        for col, at in [('economo_type', 'economo'), ('mesulam_level', 'mesulam')]:
            lab = tab[col].to_numpy(object)
            valid = np.isfinite(y) & pd.notna(lab) & (lab != 'mixed')
            spun = rb.spins(coords, hem, valid, rot)
            yy, ll, bb = y[valid], lab[valid], boots[:, valid]
            for a, b in combinations(sorted(set(ll)), 2):
                obs = yy[ll == a].mean() - yy[ll == b].mean()
                null = np.array([yy[ll[ix] == a].mean() - yy[ll[ix] == b].mean()
                                 if (ll[ix] == a).any() and (ll[ix] == b).any() else np.nan for ix in spun])
                null = null[np.isfinite(null)]; m = np.median(null)
                p = (1 + np.sum(np.abs(null - m) >= abs(obs - m))) / (len(null) + 1)
                d = np.nanmean(bb[:, ll == a], 1) - np.nanmean(bb[:, ll == b], 1)
                rows.append(dict(level=level, atlas=at, class_a=a, class_b=b, diff_a_minus_b=obs,
                                 ci95_low=np.percentile(d, 2.5), ci95_high=np.percentile(d, 97.5),
                                 spin_p=p, n_null=len(null), n_a=int((ll == a).sum()), n_b=int((ll == b).sum())))
    pw = pd.DataFrame(rows)
    assert len(pw) == 32
    pw['q_BH_pairwise32'] = multipletests(pw.spin_p, method='fdr_bh')[1]
    pw.to_csv(HERE / 'amendment1_pairwise_spin.csv', index=False)
    # DK leave-one-out
    x = dk_atlas.layer_iv_fraction_mean.to_numpy(float); y = dkm.depth_contrast.to_numpy()
    hem = dk_atlas.hemisphere.to_numpy(str)
    lo = []
    for k in range(-1, 68):
        keep = np.isfinite(x) & np.isfinite(y)
        if k >= 0:
            keep[k] = False
        spun = rb.spins(cen, hem, keep, rot)
        xx, yy = x[keep], y[keep]
        r = spearmanr(xx, yy).statistic
        null = np.array([spearmanr(xx[ix], yy).statistic for ix in spun])
        lo.append(dict(dropped='none' if k < 0 else names[k], layer_iv=np.nan if k < 0 else x[k],
                       rho=r, spin_p=(1 + np.sum(np.abs(null) >= abs(r))) / (len(null) + 1)))
    lo = pd.DataFrame(lo)
    lo.to_csv(HERE / 'amendment1_dk_loo.csv', index=False)
    print(pw.round(4).to_string()); print(lo.sort_values('rho').round(4).head(5).to_string())
    print(lo.sort_values('layer_iv', ascending=False).round(4).head(3).to_string())
    print('rho range', lo.rho[1:].min(), lo.rho[1:].max(), 'p range', lo.spin_p[1:].min(), lo.spin_p[1:].max())


if __name__ == '__main__':
    main()
