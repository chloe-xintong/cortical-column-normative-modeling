"""h (V2_POSTHOC addendum 3): A8 with the mid-depth (4-16) g basis; observed 4,687 nodes, plus V2 unit-matched on
the 4,517-node common-mask data. --draw -1 = point fit; --draw k = bootstrap draw k; --summarize.
Output: outputs/v2_simulation/posthoc/h_middepth_a8/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis_results.figure6_modeling import pca_n, task4, task6, v4z  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_point import fixed_design  # noqa: E402
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import align_basis, SEED  # noqa: E402
from posthoc import PH, data, node_delta  # noqa: E402

HO = PH / 'h_middepth_a8'
DEPTHS = slice(4, 17)
N_DRAWS = 2000


def frozen_basis():
    b = pd.read_csv(PH / 'g_middepth_basis_loadings.csv')
    assert np.array_equal(b.depth_index, np.arange(4, 17))
    return b[['PC1', 'PC2', 'PC3']].to_numpy()


def delta_full(c, ly, P, young_rows, sample, young_all):
    """A8 node Δ(55→75) T-equivalent with A8 fallback rules (SD: original young; Δ: point)."""
    scores = ly @ P
    with np.errstate(invalid='ignore'):
        sd = np.nanstd(scores[young_rows], 0, ddof=1)
        thick = np.nanmean(c['thick'][sample], 0)
    bad = ~np.isfinite(sd) | (sd <= 0)
    if bad.any():
        with np.errstate(invalid='ignore'):
            sd[bad] = np.nanstd(scores[young_all], 0, ddof=1)[bad]
    knots = v4z.spline_knots(c['age'])
    fit = v4z.fit_candidate(scores[sample], v4z.design(c, sample, 'Z2', knots), c['age'][sample], c['weights'],
                            hetero=True, scale='raw')
    ages = np.unique(np.r_[np.linspace(c['age'].min(), c['age'].max(), 101), 55., 75.])
    means, _, _ = task4.predict_depths(fit['fit'], fixed_design(ages, thick, knots))
    i55, i75 = np.searchsorted(ages, [55., 75.])
    with np.errstate(divide='ignore', invalid='ignore'):
        return (means[i75] - means[i55]) / sd, int(bad.sum())


def run(draw):
    HO.mkdir(parents=True, exist_ok=True)
    out = HO / ('point.npz' if draw < 0 else f'draw_{draw:04d}.npz')
    frozen = frozen_basis()
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')[..., DEPTHS]
    young, older = np.flatnonzero(~c['older']), np.flatnonzero(c['older'])
    assert (len(young), len(older)) == (37, 156)
    if draw < 0:
        y_s, o_s = young, older
        P = frozen
    else:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, draw]))
        y_s, o_s = rng.choice(young, len(young), replace=True), rng.choice(older, len(older), replace=True)
        P, _ = pca_n.pca_basis(ly[y_s] - pca_n.node_mean(ly[y_s]))
        P = align_basis(P[:, :3], frozen)
    sample = np.r_[y_s, o_s]
    d_full, n_sd_fb = delta_full(c, ly, P, y_s, sample, young)
    n_delta_fb = 0
    if draw >= 0:
        bad = ~np.isfinite(d_full)
        n_delta_fb = int(bad.sum())
        if n_delta_fb:
            with np.load(HO / 'point.npz') as z:
                d_full[bad] = z['delta_teq'][bad]
    assert np.isfinite(d_full).all()
    meta = task6.load(False)['metadata']
    labels = (meta['hemisphere'].astype(str) + '_' + meta['dk_label_name'].astype(str)).to_numpy()
    names = np.array(sorted(set(labels)))
    region = np.stack([d_full[labels == r].mean(0) for r in names])
    # V2 on the 4,517-node common-mask data, same participants and basis
    c5, keep, _, obs, sim = data()
    lo, ls = np.log(obs)[..., DEPTHS], np.log(sim)[..., DEPTHS]
    do, sd_o = node_delta(c5, lo, P, y_s, sample)
    ds, _ = node_delta(c5, ls, P, y_s, sample, ref_sd=sd_o)
    with np.errstate(invalid='ignore'):
        wo, ws = np.nanmean(do, 0), np.nanmean(ds, 0)
    np.savez_compressed(out, draw=draw, delta_teq=d_full.astype('f4'), whole=d_full.mean(0), region=region, region_names=names,
                        v2_obs=wo, v2_sim=ws, n_sd_fallback=n_sd_fb, n_delta_fallback=n_delta_fb, basis=P)
    print(json.dumps({'draw': draw, 'whole': d_full.mean(0).round(4).tolist(), 'v2_obs': wo.round(4).tolist(), 'v2_sim': ws.round(4).tolist()}))


def summarize():
    from statsmodels.stats.multitest import multipletests
    with np.load(HO / 'point.npz') as z:
        pw, preg, names, po, ps = z['whole'], z['region'], z['region_names'], z['v2_obs'], z['v2_sim']
    # Addendum 3a: A8 amendment 3 support rule (< 4 distinct usable young -> cell missing), as summarize_a8_bootstrap.py
    from analysis_results.normative_pcan.aging_T.summarize_a8_bootstrap import support_flags
    flags = support_flags()
    meta = task6.load(False)['metadata']
    labels = (meta['hemisphere'].astype(str) + '_' + meta['dk_label_name'].astype(str)).to_numpy()
    W, R, O, S, fb = [], [], [], [], [0, 0]
    for i in range(N_DRAWS):
        with np.load(HO / f'draw_{i:04d}.npz') as z:
            assert int(z['draw']) == i and np.array_equal(z['region_names'], names)
            d = z['delta_teq'].astype(float)
            d[flags[i]] = np.nan
            W.append(np.nanmean(d, 0))
            R.append(np.stack([np.nanmean(d[labels == r], 0) for r in names]) if flags[i].any() else z['region'])
            O.append(z['v2_obs']); S.append(z['v2_sim'])
            fb[0] += int(z['n_sd_fallback'] > 0); fb[1] += int(z['n_delta_fallback'] > 0)
    W, R, O, S = map(np.array, (W, R, O, S))
    assert np.isfinite(W).all() and np.isfinite(R).all()
    a8 = pd.read_csv(Path(__file__).resolve().parents[2] / 'normative_pcan/aging_T/a8_whole_cortex_trajectory_Teq_point.csv')
    rows = []
    for j in range(3):
        rows.append(dict(pc=j + 1, delta_whole=pw[j], ci95_low=np.percentile(W[:, j], 2.5), ci95_high=np.percentile(W[:, j], 97.5),
                         v2_obs=po[j], v2_obs_ci_low=np.percentile(O[:, j], 2.5), v2_obs_ci_high=np.percentile(O[:, j], 97.5),
                         v2_sim=ps[j], v2_sim_ci_low=np.percentile(S[:, j], 2.5), v2_sim_ci_high=np.percentile(S[:, j], 97.5),
                         ratio_sim_over_obs=ps[j] / po[j], ratio_ci_low=np.percentile(S[:, j] / O[:, j], 2.5),
                         ratio_ci_high=np.percentile(S[:, j] / O[:, j], 97.5)))
    pd.DataFrame(rows).to_csv(HO / 'h_whole_cortex.csv', index=False)
    lower = (np.sum(R <= 0, 0) + 1) / (N_DRAWS + 1)
    upper = (np.sum(R >= 0, 0) + 1) / (N_DRAWS + 1)
    p = np.minimum(1, 2 * np.minimum(lower, upper))
    q = multipletests(p.ravel(), method='fdr_bh')[1].reshape(p.shape)
    lo, hi = np.percentile(R, [2.5, 97.5], axis=0)
    reg = pd.DataFrame([dict(region=r, pc=j + 1, delta_T_equivalent=preg[i, j], ci95_low=lo[i, j], ci95_high=hi[i, j],
                             p_bootstrap_two_sided=p[i, j], q_BH_204=q[i, j], significant_q05=bool(q[i, j] < .05))
                        for i, r in enumerate(names) for j in range(3)])
    reg.to_csv(HO / 'h_dk68_inference.csv', index=False)
    (HO / 'h_metadata.json').write_text(json.dumps({'record': 'V2_POSTHOC_2026-12-06.md addendum 3 (h)', 'n_draws': N_DRAWS,
        'seed': f'SeedSequence([{SEED}, draw])', 'depths': '4-16', 'draws_with_sd_fallback': fb[0], 'support_rule': 'A8 amendment 3 (addendum 3a)', 'n_node_draw_cells_set_missing': int(flags.sum()), 'draws_with_delta_fallback': fb[1],
        'n_dk_significant_q05_by_pc': reg.groupby('pc').significant_q05.sum().astype(int).tolist()}, indent=1))
    print(pd.DataFrame(rows).round(4).to_string()); print(reg.groupby('pc').significant_q05.sum())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--draw', type=int)
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    summarize() if a.summarize else run(a.draw)
