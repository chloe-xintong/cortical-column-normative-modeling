#!/usr/bin/env python3
"""Plot Figure 4B FWHM curves for the active 313-subject cohort."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SOURCE = Path('/mnt/newStor/paros/paros_WORK/xintong/results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15/acquisition_null_matched_fwhm/cohort')
OUT = REPO / 'analysis_results/figure4/fwhm_sensitivity_313/cohort'
MANIFEST = REPO / 'manifests/figure4_coverage95_pass_313_subjects.csv'


def main():
    ids = set(pd.read_csv(MANIFEST, dtype={'subject_id': str}).subject_id)
    subject = pd.read_csv(SOURCE / 'figure4B_acquisition_subject_summary.csv')
    subject = subject.loc[subject.n_realizations.eq(100) & subject.subject_id.isin(ids)].copy()
    counts = subject.groupby(['psf_fwhm_mm', 'distance_bin_index']).subject_id.nunique()
    if not counts.eq(len(ids)).all() or counts.size != 150:
        raise ValueError('Incomplete FWHM conditions for the active cohort')
    metrics = ('real_dissimilarity', 'null_dissimilarity', 'real_minus_null_local_excess')
    group = subject.groupby(['psf_fwhm_mm', 'distance_bin_index', 'distance_bin'], as_index=False)
    rows = []
    for (fwhm, index, label), frame in group:
        row = dict(psf_fwhm_mm=fwhm, distance_bin_index=index, distance_bin=label, n_subjects=len(frame))
        for metric in metrics:
            row[metric + '_median'] = frame[metric].median()
            row[metric + '_q25'] = frame[metric].quantile(.25)
            row[metric + '_q75'] = frame[metric].quantile(.75)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(['psf_fwhm_mm', 'distance_bin_index'])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / 'figure4B_fwhm_group_summary_313.csv', index=False)

    sys.path.insert(0, str(REPO))
    from qc.publication_style import PALETTE, save_publication_figure, set_publication_style, style_axes
    set_publication_style()
    fwhms = sorted(table.psf_fwhm_mm.unique())
    colors = plt.get_cmap('viridis')(np.linspace(.08, .9, len(fwhms)))
    x = np.arange(15) * 2 + 1
    for kind in ('real_vs_null', 'residual'):
        fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
        if kind == 'real_vs_null':
            real = table.loc[table.psf_fwhm_mm.eq(fwhms[0])]
            ax.plot(x, real.real_dissimilarity_median, color=PALETTE['red'], linewidth=2.2, label='Real')
            ax.fill_between(x, real.real_dissimilarity_q25, real.real_dissimilarity_q75,
                            color=PALETTE['red'], alpha=.12, linewidth=0)
        else:
            ax.axhline(0, color='#777777', linewidth=.8, linestyle='--')
        metric = 'null_dissimilarity' if kind == 'real_vs_null' else 'real_minus_null_local_excess'
        for fwhm, color in zip(fwhms, colors):
            frame = table.loc[table.psf_fwhm_mm.eq(fwhm)]
            ax.plot(x, frame[metric + '_median'], color=color, linewidth=1.45,
                    linestyle='-' if fwhm == 2.12 else '--',
                    label=f'Null {fwhm:g} mm' if kind == 'real_vs_null' else f'{fwhm:g} mm')
        ax.set(xlabel='White-surface geodesic distance (mm)',
               ylabel='Profile-shape dissimilarity (1 − r)' if kind == 'real_vs_null'
               else 'Real − null local-excess similarity (Δr)')
        ax.legend(frameon=False, ncol=3, fontsize=8)
        style_axes(ax)
        save_publication_figure(fig, OUT / f'Figure4B_fwhm_{kind}_313')
        plt.close(fig)


if __name__ == '__main__':
    main()
