"""A10 extension (EXTENSION_PLAN.md): BigBrain Hist G1, layer-thickness shares, T1w/T2w vs young-CN baseline maps.
Spin, residual-rank partial and DK centroids reuse run_baseline.py; 10,000 rotations (seeds 20261209 + i)."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / 'scripts'))
from analysis_results.figure6_modeling import v4z  # noqa: E402
from run_baseline import residual_rank, sphere_coords, spins  # noqa: E402
sys.path.insert(0, str(REPO / 'qc'))
import publication_style as ps  # noqa: E402

SRC = HERE / 'source'
FS = Path('/home/apps/freesurfer/subjects/fsaverage/surf')
N_SPIN = 10_000
OUTCOMES = {'depth_contrast': 'Depth contrast', 'fig3_gradient': 'Fig 3 gradient', 'fig3_boundaries_middle': 'Fig 3 ends − middle'}
MAPS = {'hist_g1': 'BigBrain histological G1', 'supragranular_share': 'Supragranular (I–III) share',
        'infragranular_share': 'Infragranular (V–VI) share', 'supra_infra_ratio': 'Supra / infra ratio',
        't1w_t2w': 'T1w/T2w myelin'}
ONE_SIDED = {('t1w_t2w', 'depth_contrast')}            # expected positive (EXTENSION_PLAN.md section 3)


def barycentric_fslr(values, sph, tri, target):
    """Linear (barycentric) interpolation of fsLR values at target unit vectors via the registration sphere."""
    u = sph / np.linalg.norm(sph, axis=1)[:, None]
    inc = [[] for _ in range(len(u))]
    for k, t in enumerate(tri):
        for v in t:
            inc[v].append(k)
    _, near = cKDTree(u).query(target, k=6)
    out = np.full(len(target), np.nan)
    for i, p in enumerate(target):
        for v in near[i]:
            hit = False
            for k in inc[v]:
                w = np.linalg.solve(u[tri[k]].T, p)
                if (w >= -1e-9).all():
                    x = values[tri[k]]
                    if np.isfinite(x).all() and (x != 0).all():
                        out[i] = (w / w.sum()) @ x
                    hit = True
                    break
            if hit:
                break
        else:
            raise RuntimeError(f'no containing triangle for target {i}')
    return out


def reference_maps(atlas):
    m = pd.DataFrame({'node_position': atlas.node_position})
    for k in MAPS:
        m[k] = np.nan
    for h, H in (('lh', 'L'), ('rh', 'R')):
        rows = np.flatnonzero(atlas.hemisphere.eq(h))
        vid = atlas.fsaverage_vertex_id.to_numpy(int)[rows]
        g1 = nib.load(SRC / f'tpl-fsaverage_hemi-{H}_den-164k_desc-Hist_G1.shape.gii').agg_data()
        assert g1.shape == (163842,)
        m.loc[rows, 'hist_g1'] = g1[vid]
        L = np.column_stack([nib.load(SRC / f'tpl-fsaverage_hemi-{H}_den-164k_desc-layer{k}.shape.gii').agg_data()
                             for k in range(1, 7)])[vid].astype(float)
        tot = L.sum(1)
        good = np.isfinite(L).all(1) & (L >= 0).all(1) & (tot > 0)
        sup, inf = L[:, :3].sum(1), L[:, 4:].sum(1)
        m.loc[rows, 'supragranular_share'] = np.where(good, sup / np.where(good, tot, 1), np.nan)
        m.loc[rows, 'infragranular_share'] = np.where(good, inf / np.where(good, tot, 1), np.nan)
        m.loc[rows, 'supra_infra_ratio'] = np.where(good & (inf > 0), sup / np.where(inf > 0, inf, 1), np.nan)
        g = nib.load(SRC / f'tpl-fsLR_space-fsaverage_den-32k_hemi-{H}_sphere.surf.gii')
        sph, tri = g.agg_data('pointset'), g.agg_data('triangle')
        my = nib.load(SRC / f'neuromaps-data/annotations/hcps1200/myelinmap/fsLR/'
                      f'source-hcps1200_desc-myelinmap_space-fsLR_den-32k_hemi-{H}_feature.func.gii').agg_data().astype(float)
        full, _ = fs.read_geometry(str(FS / f'{h}.sphere.reg'))
        tgt = full[vid] / np.linalg.norm(full[vid], axis=1)[:, None]
        m.loc[rows, 't1w_t2w'] = barycentric_fslr(my, sph, tri, tgt)
    # G1 orientation (fixed rule): idiotypic mean > paralimbic mean
    lev = atlas.mesulam_level
    flip = m.hist_g1[lev.eq('idiotypic')].mean() < m.hist_g1[lev.eq('paralimbic')].mean()
    if flip:
        m['hist_g1'] *= -1
    return m, bool(flip)


def main():
    atlas = pd.read_csv(HERE / 'atlas_nodes.csv')
    dk_atlas = pd.read_csv(HERE / 'atlas_dk68.csv').sort_values('region').reset_index(drop=True)
    node_out = pd.read_csv(HERE / 'baseline_node_maps.csv')
    dk_out = pd.read_csv(HERE / 'baseline_dk_maps.csv').sort_values('region').reset_index(drop=True)
    assert np.array_equal(node_out.node_position, atlas.node_position) and np.array_equal(dk_out.region, dk_atlas.region)
    regions = atlas.region.to_numpy(str)
    names = dk_atlas.region.to_numpy(str)
    cohort = v4z.cohort(False)
    young = np.flatnonzero(~cohort['older'])
    assert len(young) == 37 and cohort['thick'].shape[1] == 4687
    with np.errstate(invalid='ignore'):
        thick_young = np.nanmean(cohort['thick'][young], 0)
    ref, flipped = reference_maps(atlas)
    ref['young_thickness_mm'] = thick_young
    ref.insert(1, 'region', regions)
    ref.to_csv(HERE / 'extension_maps_nodes.csv', index=False)
    with np.errstate(invalid='ignore'):
        dk_ref = pd.DataFrame({'region': names, **{k: [np.nanmean(ref[k].to_numpy()[regions == r]) for r in names]
                                                   for k in list(MAPS) + ['young_thickness_mm']}})
    dk_ref.to_csv(HERE / 'extension_maps_dk.csv', index=False)

    xyz, cen = sphere_coords(atlas, regions)
    rot = [Rotation.random(random_state=np.random.default_rng(20261209 + i)).as_matrix() for i in range(N_SPIN)]
    cache = {}
    rows = []
    for level, R, O, coords, hemis in (('node', ref, node_out, xyz, atlas.hemisphere.to_numpy(str)),
                                       ('dk', dk_ref, dk_out, cen, dk_atlas.hemisphere.to_numpy(str))):
        th = R.young_thickness_mm.to_numpy(float)
        for mk in MAPS:
            x = R[mk].to_numpy(float)
            for ok in OUTCOMES:
                y = O[ok].to_numpy(float)
                valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(th)
                key = (level, valid.tobytes())
                if key not in cache:
                    cache[key] = spins(coords, hemis, valid, rot)
                spun = cache[key]
                xx, yy, tt = x[valid], y[valid], th[valid]
                one = (mk, ok) in ONE_SIDED
                for version in ('raw', 'thickness_controlled'):
                    if version == 'raw':
                        obs = float(spearmanr(xx, yy).statistic)
                        null = np.array([spearmanr(xx[ix], yy).statistic for ix in spun])
                    else:
                        xr, yr = residual_rank(xx, tt[:, None]), residual_rank(yy, tt[:, None])
                        obs = float(np.corrcoef(xr, yr)[0, 1])
                        null = np.array([np.corrcoef(xr[ix], yr)[0, 1] for ix in spun])
                    p = ((1 + np.sum(null >= obs)) if one else (1 + np.sum(np.abs(null) >= abs(obs)))) / (len(null) + 1)
                    rows.append(dict(level=level, reference_map=mk, outcome=ok, version=version, rho=obs, spin_p=p,
                                     sided='one-sided (positive expected)' if one else 'two-sided',
                                     n_spatial_units=int(valid.sum()), null_median=float(np.median(null))))
                print(level, mk, ok, 'done', flush=True)
    long = pd.DataFrame(rows)
    assert len(long) == 60
    long['q_BH_60'] = multipletests(long.spin_p, method='fdr_bh')[1]
    long.to_csv(HERE / 'extension_results_long.csv', index=False)
    idx = ['level', 'reference_map', 'outcome']
    raw = long[long.version.eq('raw')].set_index(idx)[['rho', 'spin_p', 'q_BH_60', 'sided', 'n_spatial_units']]
    par = long[long.version.eq('thickness_controlled')].set_index(idx)[['rho', 'spin_p', 'q_BH_60']]
    wide = raw.join(par.add_suffix('_thickness_controlled')).reset_index()
    wide.to_csv(HERE / 'extension_results.csv', index=False)
    (HERE / 'extension_metadata.json').write_text(json.dumps({
        'plan': 'EXTENSION_PLAN.md (4b6f7c9, deviation 4c5bf9b)', 'n_young': 37, 'spins': N_SPIN, 'spin_seed': '20261209 + i',
        'hist_g1_sign_flipped': flipped, 'family': '60 tests, BH within family only',
        'thickness_control': 'young-CN mean local thickness, residual-rank partial Spearman (run_baseline.residual_rank)',
        'spearman_maps_vs_young_thickness_node': {k: float(spearmanr(ref[k], ref.young_thickness_mm, nan_policy='omit').statistic) for k in MAPS},
    }, indent=2) + '\n')
    plots(long, ref, node_out, dk_ref, dk_out)
    write_md(wide, flipped)


def plots(long, ref, node_out, dk_ref, dk_out):
    ps.set_publication_style()
    oc_col = {'depth_contrast': ps.PALETTE['blue'], 'fig3_gradient': ps.PALETTE['orange'], 'fig3_boundaries_middle': ps.PALETTE['gray']}
    fig, axes = plt.subplots(1, 2, figsize=(ps.FIGURE_WIDTH_IN, 3.0), sharey=True)
    ylab = list(MAPS)
    for ax, level in zip(axes, ('node', 'dk')):
        for j, ok in enumerate(OUTCOMES):
            for v, (mfc, dx) in {'raw': ('full', -.09), 'thickness_controlled': ('none', .09)}.items():
                d = long[(long.level == level) & (long.outcome == ok) & (long.version == v)].set_index('reference_map').loc[ylab]
                y = np.arange(len(ylab)) + (j - 1) * .25 + dx
                sig = d.q_BH_60.to_numpy() < .05
                ax.scatter(d.rho, y, s=16, color=oc_col[ok], facecolors=oc_col[ok] if mfc == 'full' else 'white',
                           linewidths=.8, zorder=3, label=f'{OUTCOMES[ok]} ({"raw" if v == "raw" else "thickness-controlled"})')
                ax.scatter(d.rho[sig], y[sig], s=40, marker='o', facecolors='none', edgecolors='black', linewidths=.5, zorder=4)
        ax.axvline(0, color='0.5', lw=.6, ls='--')
        ax.set_yticks(range(len(ylab)), [MAPS[k] for k in ylab])
        ax.invert_yaxis()
        ax.set_xlabel('Spearman ρ')
        ax.set_title('Nodes (4,687)' if level == 'node' else 'DK regions (68)', fontsize=7)
        ps.style_axes(ax)
    h, l = axes[0].get_legend_handles_labels()
    h.append(axes[0].scatter([], [], s=40, facecolors='none', edgecolors='black', linewidths=.5)); l.append('q < 0.05 (BH over 60)')
    fig.legend(h, l, ncol=4, loc='lower center', bbox_to_anchor=(.5, -.02), frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, .14, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'FigS_A10_extension_dot.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    # scatter: depth contrast vs the reference map with the largest |rho| at node level (raw)
    d = long[(long.level == 'node') & (long.outcome == 'depth_contrast') & (long.version == 'raw')]
    best = d.loc[d.rho.abs().idxmax()]
    mk = best.reference_map
    dkr = long[(long.level == 'dk') & (long.outcome == 'depth_contrast') & (long.version == 'raw') & (long.reference_map == mk)].iloc[0]
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.scatter(ref[mk], node_out.depth_contrast, s=2, color=ps.PALETTE['blue'], alpha=.35, linewidths=0, label='Nodes', rasterized=True)
    ax.scatter(dk_ref[mk], dk_out.depth_contrast, s=30, marker='o', facecolors='none', edgecolors=ps.PALETTE['orange'], linewidths=.9,
               label='DK regions')
    ax.set(xlabel=MAPS[mk], ylabel='Depth contrast, young CN\n(outer − inner MD, ×10⁻³ mm²/s)')
    ax.set_title(f'Nodes ρ = {best.rho:.2f} (spin p = {best.spin_p:.4f}); DK ρ = {dkr.rho:.2f} (spin p = {dkr.spin_p:.4f})', fontsize=6)
    ax.legend(frameon=False, fontsize=6)
    ps.style_axes(ax)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'FigS_A10_extension_scatter.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)


def write_md(wide, flipped):
    t = wide.copy()
    t['reference_map'] = t.reference_map.map(MAPS); t['outcome'] = t.outcome.map(OUTCOMES)
    cols = ['level', 'reference_map', 'outcome', 'rho', 'spin_p', 'q_BH_60', 'rho_thickness_controlled',
            'spin_p_thickness_controlled', 'q_BH_60_thickness_controlled']
    lines = ['# A10 extension — results', '', 'Plan: `EXTENSION_PLAN.md` (4b6f7c9; deviation 4c5bf9b). Exploratory; results only, no interpretation.',
             f'37 young CN; 10,000 spins; BH over these 60 tests only. Hist G1 sign flipped by the orientation rule: {flipped}. '
             'T1w/T2w × depth contrast tests are one-sided (positive expected); all others two-sided.', '',
             '| Level | Reference map | Outcome | ρ | spin p | q | ρ (thickness-controlled) | spin p | q |', '|---|---|---|---|---|---|---|---|---|']
    for r in t[cols].itertuples(index=False):
        lines.append(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]:.3f} | {r[4]:.4f} | {r[5]:.4f} | {r[6]:.3f} | {r[7]:.4f} | {r[8]:.4f} |')
    lines += ['', 'Files: `extension_results.csv` (wide), `extension_results_long.csv`, `extension_maps_nodes.csv`, `extension_maps_dk.csv`, '
              '`extension_metadata.json`, `FigS_A10_extension_dot.{png,pdf}`, `FigS_A10_extension_scatter.{png,pdf}`.', '']
    (HERE / 'EXTENSION_RESULTS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
