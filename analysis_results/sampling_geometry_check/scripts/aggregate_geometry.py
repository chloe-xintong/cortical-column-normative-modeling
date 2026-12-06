"""Pool per-subject step 3-5 metrics (amendment d) into summary tables.

Points from all 20 subjects and both hemispheres are pooled per method.
Each method's points are its own native sampling points; there is no node pairing.
Flagged (coordinate-validation gate exceedance) points are kept and counted.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'analysis_results/sampling_geometry_check'
PTS = OUT / 'geometry_points'
import sys
sys.path.insert(0, str(Path(__file__).parent))
from geometry_metrics import BIN_NAMES, FWHMS, RIBBON_CLASSES  # noqa: E402

SUBJECTS = pd.read_csv(OUT / 'subjects_20.csv')
METHODS = ('O2-FS', 'O3')
DEPTHS = np.round(np.linspace(0, 1, 21), 2)
BANDS = {'outer_20_35': [4, 5, 6, 7], 'inner_65_80': [13, 14, 15, 16]}
FIELDS = ['curvature_bin', 'pial_distance_mm', 'white_distance_mm', 'ribbon_class', 'flagged'] + \
         [f'{t}_{f}' for t in ('gm', 'csf') for f in FWHMS]


def load():
    data = {m: {k: [] for k in FIELDS + ['subject_id', 'hemisphere']} for m in METHODS}
    for sid in SUBJECTS.subject_id:
        z = dict(np.load(PTS / f'{sid}.npz'))
        ex = np.load(PTS / f'{sid}_pial_exact.npz')  # exact distances where approximation > 0.1 mm
        for m_ in METHODS:
            for h_ in ('lh', 'rh'):
                z[f'{m_}__{h_}__pial_distance_mm'] = ex[f'{m_}__{h_}__pial_distance_exact_mm']
        for m in METHODS:
            for h in ('lh', 'rh'):
                n = len(z[f'{m}__{h}__curvature_bin'])
                for k in FIELDS:
                    data[m][k].append(z[f'{m}__{h}__{k}'])
                data[m]['subject_id'].append(np.repeat(sid, n))
                data[m]['hemisphere'].append(np.repeat(h, n))
    return {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in data.items()}


def bin_masks(bins):
    yield 'all', bins >= 0
    for i, name in enumerate(BIN_NAMES):
        yield name, bins == i


def q(x, p):
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else np.nan


def main():
    data = load()
    counts, by_subject, endpoint, ribbon, purity = [], [], [], [], []
    for m, d in data.items():
        bins = d['curvature_bin']
        for name, mask in bin_masks(bins):
            counts.append(dict(method=m, curvature_bin=name, n_points=int(mask.sum()),
                               n_subjects=int(len(np.unique(d['subject_id'][mask])))))
        tab = pd.crosstab(d['subject_id'], bins).rename(columns=lambda i: BIN_NAMES[i] if i >= 0 else 'unbinned')
        tab.insert(0, 'method', m)
        by_subject.append(tab.reset_index())
        for name, mask in bin_masks(bins):
            for ep, key, di in (('pial', 'pial_distance_mm', 0), ('white', 'white_distance_mm', 20)):
                x = d[key][mask]
                endpoint.append(dict(method=m, endpoint=ep, curvature_bin=name, n_points=int(np.isfinite(x).sum()),
                                     median_mm=q(x, .5), p95_mm=q(x, .95), p99_mm=q(x, .99), max_mm=float(np.nanmax(x)) if mask.any() else np.nan,
                                     n_flagged=int(d['flagged'][mask, di].sum())))
            for di in range(1, 20):
                cls = d['ribbon_class'][mask, di]
                ok = cls >= 0
                row = dict(method=m, depth_index=di, depth=DEPTHS[di], curvature_bin=name, n_points=int(ok.sum()),
                           n_flagged=int(d['flagged'][mask, di].sum()))
                for ci, cname in enumerate(RIBBON_CLASSES):
                    row[f'fraction_{cname}'] = float((cls[ok] == ci).mean()) if ok.any() else np.nan
                ribbon.append(row)
            for fwhm in FWHMS:
                gm, csf = d[f'gm_{fwhm}'][mask].astype(float), d[f'csf_{fwhm}'][mask].astype(float)
                fl = d['flagged'][mask]
                layers = [(str(DEPTHS[di]), [di]) for di in range(21)] + list(BANDS.items())
                for label, idx in layers:
                    g, c = gm[:, idx].mean(1), csf[:, idx].mean(1)  # band: per-point mean over band depths
                    purity.append(dict(method=m, fwhm_mm=fwhm, depth=label, curvature_bin=name,
                                       n_points=int(np.isfinite(g).sum()), n_flagged=int(fl[:, idx].any(1).sum()),
                                       gm_purity_median=q(g, .5), gm_purity_p05=q(g, .05), gm_purity_p95=q(g, .95),
                                       csf_mixing_median=q(c, .5), csf_mixing_p95=q(c, .95)))
        print(m, 'done', flush=True)
    pd.DataFrame(counts).to_csv(OUT / 'curvature_bin_counts.csv', index=False)
    pd.concat(by_subject).to_csv(OUT / 'curvature_bin_counts_by_subject.csv', index=False)
    pd.DataFrame(endpoint).to_csv(OUT / 'endpoint_error.csv', index=False)
    pd.DataFrame(ribbon).to_csv(OUT / 'ribbon_containment.csv', index=False)
    pd.DataFrame(purity).to_csv(OUT / 'blurred_purity.csv', index=False)
    qc = [json.loads((PTS / f'{s}.qc.json').read_text()) for s in SUBJECTS.subject_id]
    pd.DataFrame(qc).to_csv(OUT / 'geometry_qc_by_subject.csv', index=False)


if __name__ == '__main__':
    main()
