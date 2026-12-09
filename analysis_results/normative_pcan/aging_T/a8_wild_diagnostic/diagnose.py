"""Read-only diagnosis of extreme A8 bootstrap cells. Reads A8 outputs; writes only into this folder.
Run from repo root: python -m analysis_results.normative_pcan.aging_T.a8_wild_diagnostic.diagnose
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analysis_results.figure6_modeling import pca_n, task4, task6, v4z
from analysis_results.normative_pcan.aging_T.run_a8_bootstrap import SEED, align_basis

OUT = Path(__file__).resolve().parent
A8 = OUT.parent
N = 2000
WILD = 20.


def load_draws():
    node = np.empty((N, 4687, 3), 'f8'); region = np.empty((N, 68, 3), 'f8')
    for i in range(N):
        with np.load(A8 / f'a8_bootstrap/draw_{i:04d}.npz') as z:
            node[i] = z['delta_teq']; region[i] = z['region_teq']
            names = z['region_names']
    return node, region, names


def design_stats(c, ly, P, rows, node):
    """Rows usable at `node` (finite design and PC scores), distinct participants, condition number of centred X."""
    x = v4z.design(c, rows, 'Z2', v4z.spline_knots(c['age']))[:, node]
    s = (ly[rows] @ P)[:, node]
    ok = np.isfinite(x).all(1) & np.isfinite(s).all(1)
    xx = x[ok]; xc = xx[:, 1:] - xx[:, 1:].mean(0)
    sv = np.linalg.svd(np.c_[np.ones(len(xx)), xc], compute_uv=False)
    return dict(n_rows=int(ok.sum()), n_distinct=int(len(np.unique(rows[ok]))),
                n_young_rows=int((~c['older'][rows][ok]).sum()),
                n_young_distinct=int(len(np.unique(rows[ok][~c['older'][rows][ok]]))),
                thick_min=float(xx[:, -1].min()), thick_max=float(xx[:, -1].max()),
                thick_sd=float(xx[:, -1].std()), cond=float(sv[0] / sv[-1]))


def resample(c, draw):
    young = np.flatnonzero(~c['older']); older = np.flatnonzero(c['older'])
    rng = np.random.default_rng(np.random.SeedSequence([SEED, draw]))
    return np.r_[rng.choice(young, len(young), replace=True), rng.choice(older, len(older), replace=True)]


def summarize(node, region, names, labels, tag):
    whole = node.mean(axis=1)                                     # A8 whole-cortex: plain mean over nodes
    lo_w, hi_w = np.percentile(whole, [2.5, 97.5], axis=0)
    lt = (np.sum(region <= 0, 0) + 1) / (N + 1); ut = (np.sum(region >= 0, 0) + 1) / (N + 1)
    p = np.minimum(1, 2 * np.minimum(lt, ut))
    q = multipletests(p.ravel(), method='fdr_bh')[1].reshape(68, 3)
    return dict(tag=tag, whole_lo=lo_w, whole_hi=hi_w, p=p, q=q, nsig=[int((q[:, j] < .05).sum()) for j in range(3)])


def main():
    meta = task6.load(False)['metadata']
    labels = (meta['hemisphere'].astype(str) + '_' + meta['dk_label_name'].astype(str)).to_numpy()
    node, region, names = load_draws()

    # --- extreme cells
    wild = np.abs(node) > WILD
    cells = np.argwhere(wild)
    cell_df = pd.DataFrame(cells, columns=['draw', 'node', 'pc_index'])
    cell_df['pc'] = cell_df.pc_index + 1
    cell_df['value'] = node[wild]
    cell_df['region'] = labels[cell_df.node]
    cell_df.drop(columns='pc_index').to_csv(OUT / 'wild_cells.csv', index=False)
    mx = np.abs(node).max(axis=(1, 2))
    gap = dict(max_abs_per_draw_quantiles={str(q): float(np.quantile(mx, q)) for q in (.5, .9, .95, .965, .97, .99)},
               draws_max_between_5_and_20=int(((mx > 5) & (mx <= 20)).sum()),
               draws_max_above_20=int((mx > 20).sum()), largest_nonwild=float(np.abs(node[~wild]).max()))

    # --- (a) node facts
    ex = pd.read_csv(A8.parents[1] / 'figure6_modeling/outputs/v2_simulation/excluded_170_nodes.csv')
    exset = set(zip(ex.hemisphere, ex.ico_node_id))
    pos = pd.read_csv(A8.parents[1] / 'figure6_modeling/outputs/task6/t_layer/positions.csv')
    pos = pos.query('depth_index == 0').sort_values('node_position').reset_index(drop=True)
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')
    young = ~c['older']
    mu = pca_n.node_mean(ly[young]); P, _ = pca_n.pca_basis(ly[young] - mu); P[:, 1] *= -1
    frozen = pd.read_csv(A8.parents[1] / 'figure6_modeling/outputs/pca_n/basis_loadings.csv')[['PC1', 'PC2', 'PC3']].to_numpy()
    frozen[:, 1] *= -1
    all_rows = np.arange(len(c['ids']))
    pt = pd.read_csv(A8 / 'a8_node_delta_point.csv')
    # Reference: distribution of the full-sample condition number and usable rows over all nodes
    ref = [design_stats(c, ly, P, all_rows, k) for k in range(4687)]
    ref = pd.DataFrame(ref)
    ref.to_csv(OUT / 'all_nodes_full_sample_design.csv', index_label='node')
    rows = []
    for k in sorted(cell_df.node.unique()):
        d = design_stats(c, ly, P, all_rows, k)
        drs = sorted(cell_df.loc[cell_df.node == k, 'draw'].unique())
        per_draw = []
        for dr in drs:
            r = resample(c, dr)
            # basis for this draw (as run_a8_bootstrap)
            ys = r[:37]
            m = pca_n.node_mean(ly[ys]); B, _ = pca_n.pca_basis(ly[ys] - m); B = align_basis(B, frozen)
            per_draw.append(design_stats(c, ly, B, r, k))
        pdd = pd.DataFrame(per_draw)
        rows.append(dict(node=int(k), hemisphere=pos.hemisphere[k], ico_node_id=int(pos.ico_node_id[k]),
                         dk=labels[k], in_excluded_170=(pos.hemisphere[k], int(pos.ico_node_id[k])) in exset,
                         n_wild_draws=len(drs), pcs=sorted(cell_df.loc[cell_df.node == k, 'pc'].unique().tolist()),
                         point_delta_teq=[round(float(pt.loc[k, f'PC{j}_delta_T_equivalent']), 3) for j in (1, 2, 3)],
                         full_n_rows=d['n_rows'], full_n_young=d['n_young_rows'],
                         full_thick_range=[round(d['thick_min'], 2), round(d['thick_max'], 2)],
                         full_cond=round(d['cond'], 1),
                         full_cond_percentile_over_nodes=round(float((ref.cond < d['cond']).mean() * 100), 1),
                         full_n_rows_percentile_over_nodes=round(float((ref.n_rows < d['n_rows']).mean() * 100), 1),
                         wild_draws_n_distinct_median=float(pdd.n_distinct.median()),
                         wild_draws_n_young_distinct_range=[int(pdd.n_young_distinct.min()), int(pdd.n_young_distinct.max())],
                         wild_draws_thick_sd_median=round(float(pdd.thick_sd.median()), 3),
                         wild_draws_cond_median=round(float(pdd.cond.median()), 1),
                         wild_draws_cond_max=round(float(pdd.cond.max()), 1)))
        pdd.insert(0, 'draw', drs); pdd.insert(0, 'node', k)
        pdd.to_csv(OUT / f'node_{k}_wild_draw_designs.csv', index=False)
    nodes_df = pd.DataFrame(rows)
    nodes_df.to_csv(OUT / 'wild_nodes.csv', index=False)

    # --- (b)/(c) summaries as reported, then with the extreme cells set to missing
    base = summarize(node, region, names, labels, 'as_reported')
    clean = node.copy(); clean[wild] = np.nan
    reg_clean = region.copy()
    hit_draws = np.unique(cells[:, 0])
    check = np.stack([np.nanmean(node[0][labels == r], axis=0) for r in names])
    assert np.allclose(check, region[0], atol=1e-4)                # region_teq = nanmean of node delta_teq
    for dr in hit_draws:
        reg_clean[dr] = np.stack([np.nanmean(clean[dr][labels == r], axis=0) for r in names])
    whole_clean = np.nanmean(clean, axis=1)
    alt = summarize(np.nan_to_num(clean, nan=0), reg_clean, names, labels, 'wild_missing')
    alt['whole_lo'], alt['whole_hi'] = np.percentile(whole_clean, [2.5, 97.5], axis=0)
    whole_point = pt[[f'PC{j}_delta_T_equivalent' for j in (1, 2, 3)]].mean().to_numpy()
    whole_rep = node.mean(axis=1)
    affected_regions = sorted(set(labels[cells[:, 1]]))
    reg_rows = []
    for r in affected_regions:
        i = list(names).index(r)
        for j in range(3):
            reg_rows.append(dict(region=r, pc=j + 1, p_reported=base['p'][i, j], q_reported=base['q'][i, j],
                                 p_wild_missing=alt['p'][i, j], q_wild_missing=alt['q'][i, j],
                                 sig_reported=bool(base['q'][i, j] < .05), sig_wild_missing=bool(alt['q'][i, j] < .05)))
    pd.DataFrame(reg_rows).to_csv(OUT / 'affected_regions_p_q.csv', index=False)
    flips = int(((base['q'] < .05) != (alt['q'] < .05)).sum())
    res = dict(
        threshold_abs_delta_teq=WILD, n_wild_cells=int(wild.sum()), n_draws_with_wild=int(len(hit_draws)),
        gap=gap, whole_cortex_point=whole_point.tolist(),
        whole_cortex_reported_ci=[base['whole_lo'].tolist(), base['whole_hi'].tolist()],
        whole_cortex_wild_missing_ci=[alt['whole_lo'].tolist(), alt['whole_hi'].tolist()],
        whole_cortex_draws_distorted=int((np.abs(whole_rep - whole_clean) > 1e-3).any(1).sum()),
        whole_cortex_max_abs_draw_reported=float(np.abs(whole_rep).max()),
        n_sig_reported=base['nsig'], n_sig_wild_missing=alt['nsig'], n_decision_flips=flips,
        affected_regions=affected_regions)
    (OUT / 'diagnosis.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    print(nodes_df.T.to_string())


if __name__ == '__main__':
    main()
