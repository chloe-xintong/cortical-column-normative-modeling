"""Whole-cortex thickness-adjusted MD-depth profile for Fig 3 (raw vs adjusted).

Same procedure as figure3/computation/figure3_panel_a_plot.py::whole_cortex_profiles
(vertex mean within subject over analysis-mask vertices with finite thickness, then
equal-subject group mean, SD and two-sided 95% t CI), applied to the saved
adjusted_profiles/*.npz. The raw profile is recomputed with the same code and checked
against the saved figure3A_whole_cortex_group_profile.csv before the adjusted one is written.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

F3 = Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure3_depth_thickness_coverage95')
OUT = Path(__file__).resolve().parent / 'derived'
OUT.mkdir(exist_ok=True)


def group(subject_means):
    g = pd.DataFrame(subject_means).T          # depth x subject → transpose below
    arr = np.vstack(subject_means)             # subjects x 21
    n = arr.shape[0]; mean = arr.mean(0); sd = arr.std(0, ddof=1)
    half = student_t.ppf(.975, n - 1) * sd / np.sqrt(n)
    return pd.DataFrame({'depth_index': np.arange(21), 'normalized_depth': np.arange(21) / 20, 'mean_md': mean,
                         'sd_md': sd, 'n_subjects': n, 'ci95_halfwidth': half,
                         'ci95_lower': mean - half, 'ci95_upper': mean + half})


def main():
    subjects = pd.read_csv(F3 / 'tables/figure3_subjects.csv', dtype={'subject_id': str}).subject_id.tolist()
    mask = np.load(F3 / 'tables/figure3_analysis_mask.npy').reshape(-1).astype(bool)   # lh then rh
    raw = np.load(F3 / 'cache/raw_md.npy', mmap_mode='r')
    thickness = np.load(F3 / 'cache/thickness.npy', mmap_mode='r')
    raw_means, adj_means, n_vertices = [], [], []
    spatial = []   # per subject x depth: spatial SD across vertices and Pearson r with thickness, raw and adjusted
    for i, s in enumerate(subjects):
        valid = mask & np.isfinite(thickness[i])
        raw_means.append(np.asarray(raw[i, valid], float).mean(0))
        adj = np.concatenate([np.load(F3 / f'adjusted_profiles/{s}_{h}_adjusted_md.npz')['profiles'] for h in ('lh', 'rh')]).astype(float)
        vals = adj[valid]
        if not np.isfinite(vals).all():
            raise ValueError(f'{s}: non-finite adjusted values inside the analysis vertices')
        adj_means.append(vals.mean(0)); n_vertices.append(int(valid.sum()))
        rv = np.asarray(raw[i, valid], float); th = np.asarray(thickness[i, valid], float); thc = th - th.mean()
        for version, v in (('raw', rv), ('adjusted', vals)):
            vc = v - v.mean(0)
            r = (thc @ vc) / np.sqrt((thc ** 2).sum() * (vc ** 2).sum(0))
            for d in range(21):
                spatial.append(dict(subject_id=s, version=version, depth_index=d, spatial_sd=v[:, d].std(ddof=1), r_thickness=r[d]))
    raw_g = group(raw_means)
    saved = pd.read_csv(F3 / 'tables/figure3A_whole_cortex_group_profile.csv')
    if not np.allclose(raw_g[['mean_md', 'sd_md', 'ci95_lower', 'ci95_upper']], saved[['mean_md', 'sd_md', 'ci95_lower', 'ci95_upper']], rtol=1e-6):
        raise RuntimeError('Recomputed raw whole-cortex profile does not match the saved table')
    adj_g = group(adj_means)
    adj_g.to_csv(OUT / 'figure3D_whole_cortex_adjusted_group_profile.csv', index=False)
    pd.DataFrame(np.vstack(adj_means), index=subjects).assign(n_valid_vertices=n_vertices).to_csv(
        OUT / 'figure3D_subject_whole_cortex_adjusted_profiles.csv')
    sp = pd.DataFrame(spatial)
    sp.to_csv(OUT / 'figure3D_subject_whole_cortex_spatial_metrics.csv', index=False)
    rows = []
    for (version, d), g in sp.groupby(['version', 'depth_index']):
        for metric in ('spatial_sd', 'r_thickness'):
            x = g[metric].to_numpy(); n = len(x); m = x.mean(); h = student_t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
            rows.append(dict(version=version, depth_index=d, normalized_depth=d / 20, metric=metric, mean=m,
                             ci95_lower=m - h, ci95_upper=m + h, n_subjects=n))
    pd.DataFrame(rows).to_csv(OUT / 'figure3D_whole_cortex_spatial_metrics_group.csv', index=False)
    print('raw check passed; adjusted written:', OUT / 'figure3D_whole_cortex_adjusted_group_profile.csv')


if __name__ == '__main__':
    main()
