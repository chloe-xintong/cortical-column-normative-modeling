"""CN194: per-ico4-node age regression of individual curv, |curv|, sulc vs thickness.

Native lh/rh.curv and .sulc are mapped to fsaverage nodes with the saved native
triangle + barycentric weights from each subject's profile file (same mapping as
MD columns). Model per node: value ~ 1 + age + sex + protocol_P2 (OLS).
"""
from pathlib import Path
import numpy as np, pandas as pd, nibabel.freesurfer.io as fsio
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'outputs'; OUT.mkdir(exist_ok=True)
FS = Path('/mnt/newStor/paros/paros_WORK/xintong/data/processed/t1_freesurfer')
PROF = Path('/mnt/newStor/paros/paros_WORK/xintong/results/fsaverage_result/columns')

c = pd.read_csv(REPO/'analysis_results/spatial_scale_cn194/outputs/inputs/cohort.csv')
assert len(c) == 194
fm = pd.read_csv('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/feature_metadata/features_ico4_md.csv') \
    if Path('/mnt/newStor/paros/paros_WORK/xintong/results/figure5_age_prediction/feature_metadata/features_ico4_md.csv').exists() else None
if fm is None:
    import sys; sys.path.insert(0, str(REPO/'analysis_results/representation_step1/scripts'))
    from prepare_inputs import FEATURE
    fm = pd.read_csv(FEATURE/'feature_metadata/features_ico4_md.csv')
nodes = fm[fm.depth_index == 0][['hemisphere', 'fsaverage_vertex_id', 'dk_label_name']].reset_index(drop=True)
print('ico4 nodes', len(nodes))

measures = ['thickness', 'curv', 'abs_curv', 'sulc']
data = {m: np.full((len(c), len(nodes)), np.nan) for m in measures}
for i, sid in enumerate(c.subject_id):
    for hemi in ['lh', 'rh']:
        sel = (nodes.hemisphere == hemi).to_numpy(); v = nodes.fsaverage_vertex_id[sel].to_numpy()
        with np.load(PROF/sid/'profiles'/f'{sid}_{hemi}_md_profiles.npz') as z:
            tri = z['native_triangle_vertex_ids'][v].astype(int); w = z['barycentric_weights'][v].astype(float)
            ok = (z['in_analysis_mask'][v] & z['column_valid'][v] & z['mapping_valid'][v]).astype(bool)
            th = z['cortical_thickness'][v].astype(float)
        curv = fsio.read_morph_data(str(FS/sid/'surf'/f'{hemi}.curv')).astype(float)
        sulc = fsio.read_morph_data(str(FS/sid/'surf'/f'{hemi}.sulc')).astype(float)
        t2 = np.clip(tri, 0, len(curv)-1)
        vals = dict(thickness=th, curv=(w*curv[t2]).sum(1), abs_curv=(w*np.abs(curv[t2])).sum(1), sulc=(w*sulc[t2]).sum(1))
        for m in measures:
            x = vals[m].copy(); x[~ok] = np.nan; data[m][i, sel] = x
    if i % 40 == 0: print(i, sid, flush=True)
np.savez_compressed(OUT/'ico4_node_values.npz', subject_id=c.subject_id.to_numpy(), **data)

age = c.age_at_scan.to_numpy(float)
X = np.column_stack([np.ones(len(c)), age, (c.SUBJECT_SEX == c.SUBJECT_SEX.iloc[0]).astype(float), c.protocol_p2.to_numpy(float)])
rows = []
for m in measures:
    Y = data[m]
    for j in range(Y.shape[1]):
        y = Y[:, j]; k = np.isfinite(y)
        if k.sum() < 50: continue
        Xk, yk = X[k], y[k]
        b, *_ = np.linalg.lstsq(Xk, yk, rcond=None); r = yk - Xk@b; df = k.sum()-Xk.shape[1]
        se = np.sqrt(r@r/df * np.linalg.inv(Xk.T@Xk)[1, 1]); t = b[1]/se
        rows.append(dict(measure=m, node=j, hemisphere=nodes.hemisphere[j], dk=nodes.dk_label_name[j], n=int(k.sum()),
                         slope_per_decade=10*b[1], node_mean=yk.mean(), node_sd=yk.std(ddof=1),
                         slope_decade_over_sd=10*b[1]/yk.std(ddof=1), partial_r=t/np.sqrt(t*t+df),
                         t=t, p=2*stats.t.sf(abs(t), df)))
r = pd.DataFrame(rows)
from scipy.stats import false_discovery_control
r['q_fdr'] = np.nan
for m in measures:
    s = r.measure == m; r.loc[s, 'q_fdr'] = false_discovery_control(r.loc[s, 'p'].to_numpy())
r.to_csv(OUT/'node_age_regression.csv', index=False)

def summ(g):
    pr = g.partial_r
    return pd.Series(dict(n_nodes=len(g),
        median_slope_per_decade=g.slope_per_decade.median(), median_node_sd=g.node_sd.median(),
        median_abs_slope_decade_over_sd=g.slope_decade_over_sd.abs().median(),
        p90_abs_slope_decade_over_sd=g.slope_decade_over_sd.abs().quantile(.9),
        median_partial_r=pr.median(), median_abs_partial_r=pr.abs().median(),
        p90_abs_partial_r=pr.abs().quantile(.9),
        frac_p05=(g.p < .05).mean(), frac_fdr05=(g.q_fdr < .05).mean(),
        frac_fdr05_neg=((g.q_fdr < .05) & (g.t < 0)).mean(), frac_fdr05_pos=((g.q_fdr < .05) & (g.t > 0)).mean(),
        frac_abs_r_gt_0_2=(pr.abs() > .2).mean(), frac_abs_r_gt_0_3=(pr.abs() > .3).mean()))
s = r.groupby('measure', sort=False).apply(summ)
s.to_csv(OUT/'summary.csv'); pd.set_option('display.width', 250); print(s.T.to_string())
# Global (whole-cortex mean) age effect per subject
g = []
for m in measures:
    y = np.nanmean(data[m], 1); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    rr = stats.pearsonr(age, y); g.append(dict(measure=m, global_mean_slope_per_decade=10*b[1], pearson_r_age=rr[0], p=rr[1]))
print(pd.DataFrame(g).to_string()); pd.DataFrame(g).to_csv(OUT/'global_mean_age.csv', index=False)
