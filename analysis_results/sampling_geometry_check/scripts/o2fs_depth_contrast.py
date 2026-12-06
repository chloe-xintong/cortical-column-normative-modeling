"""R9 depth contrast (outer 20-35% minus inner 65-80%) recomputed from O2-FS 21-depth profiles.

Same 193 CN participants, 4,517-node R9 mask, covariates (age decade, sex, mean O3
cortical thickness, as in R9 participant_values.csv), Models A/B (OLS, HC3) and
bootstrap (seed 1969, 10,000 draws) as analysis_results/figure6_modeling/depth_contrast_r9.py.
Because n and seed are identical, bootstrap draw d resamples the same participants
as the stored O3 bootstrap, so O2-FS minus O3 differences are paired.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from analysis_results.figure6_modeling import depth_contrast_r9 as r9  # noqa: E402

R9 = ROOT / 'analysis_results/figure6_modeling/outputs/depth_contrast_r9'
OUT = ROOT / 'analysis_results/sampling_geometry_check'
O2 = Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/outputs/option2_fs_baselines/features')


def main():
    pv = pd.read_csv(R9 / 'participant_values.csv', dtype={'subject_id': str})
    mask = pd.read_csv(R9 / 'node_mask.csv').in_mask.to_numpy(bool)
    order = pd.read_csv(O2 / 'subject_order.csv', dtype={'subject_id': str})
    assert (order.subject_id.values[pv.matrix_row_index.values] == pv.subject_id.values).all()
    meta = pd.read_csv(O2 / 'feature_metadata/features_o2fs_ico4_md.csv')
    nodes = r9.node_metadata()
    assert (meta.fsaverage_vertex_id.values[::21] == nodes.fsaverage_vertex_id.values).all()
    assert (meta.depth_index.values == np.tile(np.arange(21), len(nodes))).all()
    md = np.load(O2 / 'matrices/X_o2fs_ico4_md.npy', mmap_mode='r')
    idx = np.flatnonzero(mask)
    cols = (idx[:, None] * 21 + np.arange(21)).ravel()
    prof = np.asarray(md[pv.matrix_row_index.values][:, cols], float).reshape(len(pv), len(idx), 21)
    prof[~(np.isfinite(prof) & (prof > 0)).all(-1)] = np.nan
    vals, _, valid = r9.whole_cortex(prof, None, np.zeros(prof.shape[:2]))
    people = pv[['subject_id', 'age', 'group', 'SUBJECT_SEX', 'matrix_row_index', 'age_decade', 'sex', 'thickness']].copy()
    assert all(np.isfinite(v).all() and (v > 0).all() for t in vals.values() for v in t)
    fr = r9.frames(people, vals)
    point, _ = r9.fit_all(fr)
    boot = r9.bootstrap(fr, r9.DRAWS, r9.SEED)
    o3_point = pd.read_csv(R9 / 'whole_cortex_fits.csv')
    o3_boot = pd.read_csv(R9 / 'bootstrap_betas.csv.gz')
    rows = []
    for j, (model, b) in enumerate(r9.FITS):
        o2r = point[(point.model == model) & (point.boundary == b)].iloc[0]
        o3r = o3_point[(o3_point.model == model) & (o3_point.boundary == b)].iloc[0]
        diff = boot[f"{model}_{b}"].to_numpy() - o3_boot[f"{model}_{b}"].to_numpy()
        lo, hi = np.quantile(diff, [.025, .975])
        for meth, r in (('O3', o3r), ('O2-FS', o2r)):
            rows.append(dict(model=model, boundary=b, method=meth, beta_per_decade=r.beta, se_hc3=r.se,
                             ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, n=int(r.n)))
        rows.append(dict(model=model, boundary=b, method='O2-FS minus O3', beta_per_decade=o2r.beta - o3r.beta,
                         ci_low=lo, ci_high=hi, p=float(min(1, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))),
                         n=int(o2r.n)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'depth_contrast_o2fs_vs_o3.csv', index=False)
    people.assign(**{f'{k}_{b}': v for b, t in vals.items() for k, v in zip(('outer', 'inner', 'ribbon'), t)},
                  n_valid_nodes=valid.sum(1)).to_csv(OUT / 'depth_contrast_o2fs_participant_values.csv', index=False)
    boot.to_csv(OUT / "depth_contrast_o2fs_bootstrap_betas.csv.gz", index=False)
    print(table.round(4).to_string())


if __name__ == '__main__':
    main()
