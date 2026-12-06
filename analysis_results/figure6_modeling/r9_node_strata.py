"""R9 node-level depth-contrast age slopes (models A, B) stratified by A9 predictors. Record: R9_NODE_STRATA_2026-12-06.md.
Output: outputs/r9_node_strata/{node_slopes,quintiles,correlations}.csv, run_metadata.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'v2sim'))
sys.path.insert(0, str(HERE.parents[1]))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9  # noqa: E402
from analysis_results.normative_pcan.aging_T import run_a9  # noqa: E402
from analyze import load_c, subset, load_sim  # noqa: E402
from common import nodes  # noqa: E402
from posthoc import spin_setup, COND, PH  # noqa: E402

OUT = HERE / 'outputs/r9_node_strata'
B_DRAWS, B_SEED = 2000, 1969


def node_fit(y, c, w):
    """Weighted per-node OLS slopes of age/10 for models A and B. y (n, N, 21); w (n,) bootstrap counts."""
    yy = np.where(np.isfinite(y).all(-1, keepdims=True), y, np.nan)
    o, i, R = r9.contrast(yy, r9.OUTER, r9.INNER)
    C, R = (o - i) * r9.UNIT, R * r9.UNIT
    T = c['thick']
    V = np.isfinite(C) & np.isfinite(T)
    W = (w[:, None] * V).T                                    # (N, n)
    n, N = C.shape
    a = np.broadcast_to(c['age'][:, None] / 10, (n, N))
    f = np.broadcast_to((c['sex'] == 2).astype(float)[:, None], (n, N))
    cols = [np.ones((n, N)), a, f, np.nan_to_num(T)]
    yv = np.nan_to_num(C).T
    out = {}
    for model, extra in (('A', []), ('B', [np.nan_to_num(R)])):
        X = np.stack(cols + extra, -1).transpose(1, 0, 2)    # (N, n, k)
        XtX = np.einsum('nik,ni,nil->nkl', X, W, X)
        Xty = np.einsum('nik,ni,ni->nk', X, W, yv)
        out[model] = np.linalg.solve(XtX, Xty[..., None])[:, 1, 0]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = load_c()
    keep = nodes().in_mask.to_numpy(bool)
    c5 = subset(c, keep)
    y = c5['y'].astype(float)
    w1 = np.ones(len(c5['ids']))

    # check: common-mask model A reproduces the V2 post-hoc observed map
    sim = load_sim(c5['ids'], COND, keep)
    yc = y.copy(); yc[~np.isfinite(sim) | ~np.isfinite(yc)] = np.nan
    ref = pd.read_csv(PH / 'b_node_maps.csv').R9_A_slope_obs.to_numpy()
    chk = node_fit(yc, c5, w1)['A']
    assert np.allclose(chk, ref, rtol=1e-8, atol=1e-10), np.nanmax(np.abs(chk - ref))
    del sim, yc

    point = node_fit(y, c5, w1)
    pos = pd.read_csv(HERE / 'outputs/task6/t_layer/positions.csv')
    meta = pos.loc[pos.depth_index.eq(0)].sort_values('node_position').reset_index(drop=True)
    labels = (meta.hemisphere + '_' + meta.dk_label_name).to_numpy(str)[keep]
    import nibabel.freesurfer.io as fsio
    pred = {'csf_increase': pd.read_csv(run_a9.ROOT / 'a9_outer_csf_age_slope.csv').csf_age_slope_per_year.to_numpy(float)[keep]}
    for name in ('sulc', 'curv'):
        arr = np.full(len(meta), np.nan)
        for h in ('lh', 'rh'):
            ix = np.flatnonzero(meta.hemisphere.eq(h))
            arr[ix] = fsio.read_morph_data(str(run_a9.FS / f'{h}.{name}'))[meta.fsaverage_vertex_id.to_numpy(int)[ix]]
        pred[name] = arr[keep]
    maps = {k: v for k, v in point.items()}
    assert all(np.isfinite(v).all() for v in [*maps.values(), *pred.values()])
    pd.DataFrame({'node_index': np.flatnonzero(keep), 'slope_A': maps['A'], 'slope_B': maps['B'], **pred}).to_csv(
        OUT / 'node_slopes.csv', index=False)

    rng = np.random.default_rng(B_SEED)
    n = len(c5['ids'])
    boot = {m: np.empty((B_DRAWS, keep.sum()), np.float32) for m in maps}
    for d in range(B_DRAWS):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        fit = node_fit(y, c5, w)
        for m in maps:
            boot[m][d] = fit[m]
        if d % 200 == 0:
            print('boot', d, flush=True)

    spins = spin_setup(keep)
    effective = len({ix.tobytes() for ix in spins})
    qrows, crows = [], []
    for name, x in pred.items():
        order = np.lexsort((np.arange(len(x)), x))
        bins = np.empty(len(x), int)
        for k, ix in enumerate(np.array_split(order, 5)):
            bins[ix] = k
        for m, v in maps.items():
            for k in range(5):
                ok = bins == k
                lo, hi = np.percentile(boot[m][:, ok].mean(1), [2.5, 97.5])
                qrows.append(dict(predictor=name, model=m, quintile=k + 1, n_nodes=int(ok.sum()), slope=v[ok].mean(),
                                  ci95_low=lo, ci95_high=hi))
            for resid in (False, True):
                xx = run_a9.demean(x, labels) if resid else x
                vv = run_a9.demean(v, labels) if resid else v
                obs = run_a9.corr(xx, vv)
                bc = np.array([run_a9.corr(xx, run_a9.demean(b.astype(float), labels) if resid else b) for b in boot[m]])
                null = np.array([run_a9.corr(run_a9.demean(x[ix], labels) if resid else x[ix], vv) for ix in spins])
                crows.append(dict(predictor=name, model=m, dk_demeaned=resid, n_nodes=len(x), rho=obs,
                                  ci95_low=np.percentile(bc, 2.5), ci95_high=np.percentile(bc, 97.5),
                                  spin_p=(1 + np.sum(np.abs(null) >= abs(obs))) / (len(spins) + 1)))
        print('done', name, flush=True)
    q, cr = pd.DataFrame(qrows), pd.DataFrame(crows)
    q.to_csv(OUT / 'quintiles.csv', index=False); cr.to_csv(OUT / 'correlations.csv', index=False)
    (OUT / 'run_metadata.json').write_text(json.dumps({
        'record': 'R9_NODE_STRATA_2026-12-06.md', 'n_cn': int(n), 'n_nodes': int(keep.sum()),
        'bootstrap': {'draws': B_DRAWS, 'seed': B_SEED}, 'spin': {'n': len(spins), 'seed': run_a9.SEED, 'effective': effective},
        'reproduced': 'v2_simulation/posthoc/b_node_maps.csv::R9_A_slope_obs (common mask)'}, indent=1))
    print(q.round(4).to_string()); print(cr.round(4).to_string())


if __name__ == '__main__':
    main()
