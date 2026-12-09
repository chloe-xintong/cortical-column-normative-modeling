#!/usr/bin/env python3
"""Render F3a/F3b from the completed 325-subject matched-FWHM run."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SOURCE = Path('/mnt/newStor/paros/paros_WORK/xintong/results/qc/full_cohort_spatial_scale/figure4_ico5_formal_k15/acquisition_null_matched_fwhm/cohort')
OUT = REPO / 'analysis_results/figure4/f3_fwhm/cohort'


def main():
    subject = pd.read_csv(SOURCE / 'figure4B_acquisition_subject_summary.csv')
    subject = subject.loc[subject.n_realizations.eq(100) & subject.psf_fwhm_mm.isin((0, 2.12))]
    if not subject.groupby(['psf_fwhm_mm', 'distance_bin_index']).subject_id.nunique().eq(325).all():
        raise ValueError('F3a requires 325 subjects in every bin')
    rng = np.random.default_rng(20261020)
    rows = []
    for (fwhm, bin_index), part in subject.groupby(['psf_fwhm_mm', 'distance_bin_index']):
        for metric in ('real_dissimilarity', 'null_dissimilarity'):
            values = part[metric].to_numpy()
            indices = rng.integers(0, len(values), size=(10000, len(values)))
            medians = np.median(values[indices], axis=1)
            rows.append(dict(psf_fwhm_mm=fwhm, distance_bin_index=bin_index, metric=metric,
                             median=np.median(values), ci_low=np.quantile(medians, .025),
                             ci_high=np.quantile(medians, .975), n_subjects=len(values)))
    curves = pd.DataFrame(rows)
    near = pd.read_csv(SOURCE / 'figure4B_nearest_bin_gain_summary.csv').sort_values('psf_fwhm_mm')
    if not near.n_subjects.eq(325).all():
        raise ValueError('F3b requires 325 subjects per condition')
    left, right = near.loc[near.psf_fwhm_mm.eq(4)].iloc[0], near.loc[near.psf_fwhm_mm.eq(5)].iloc[0]
    tip = 4 + left.gain_bootstrap_ci_low / (left.gain_bootstrap_ci_low - right.gain_bootstrap_ci_low)
    OUT.mkdir(parents=True, exist_ok=True)
    curves.to_csv(OUT / 'F3a_curve_95ci.csv', index=False)
    near.to_csv(OUT / 'F3b_fwhm_sensitivity_95ci.csv', index=False)

    sys.path.insert(0, str(REPO))
    from qc.publication_style import save_publication_figure, set_publication_style, style_axes
    set_publication_style()
    fig, ax = plt.subplots(figsize=(6.5, 3.7), constrained_layout=True)
    for fwhm, metric, label, color, style in (
        (0, 'real_dissimilarity', 'Real', '#b64a45', '-'),
        (0, 'null_dissimilarity', 'Null: 0 mm', '#648cae', '--'),
        (2.12, 'null_dissimilarity', 'Null: 2.12 mm', '#217e81', '-'),
    ):
        part = curves.loc[curves.psf_fwhm_mm.eq(fwhm) & curves.metric.eq(metric)].sort_values('distance_bin_index')
        x = part.distance_bin_index.to_numpy() * 2 + 1
        ax.plot(x, part['median'], color=color, linestyle=style, linewidth=1.8, label=label)
        ax.fill_between(x, part.ci_low, part.ci_high, color=color, alpha=.16, linewidth=0)
    ax.set(xlabel='White-surface geodesic distance (mm)', ylabel='Profile-shape dissimilarity (1 − r)')
    ax.legend(frameon=False)
    style_axes(ax)
    save_publication_figure(fig, OUT / 'F3a_real_vs_null')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.7), constrained_layout=True)
    x = near.psf_fwhm_mm.to_numpy()
    ax.errorbar(x, near.gain_median,
                yerr=[near.gain_median - near.gain_bootstrap_ci_low,
                      near.gain_bootstrap_ci_high - near.gain_median],
                fmt='o-', color='#265c80', capsize=2.5, linewidth=1.4,
                label='Median and 95% CI')
    ax.axhline(0, color='#666666', linestyle='--', linewidth=.9)
    ax.axvline(1.69, color='#9cc9ca', linewidth=1.2, label='1.69 mm')
    ax.axvline(2.12, color='#217e81', linewidth=1.4, label='Measured: 2.12 mm')
    ax.axvline(tip, color='#b45c48', linestyle=':', linewidth=1.5, label=f'Tipping point: {tip:.2f} mm')
    ax.set(xlabel='Null-model FWHM (mm)', ylabel='Real − null local-excess similarity, 0–2 mm (Δr)',
           xticks=np.arange(0, 7))
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    save_publication_figure(fig, OUT / 'F3b_fwhm_sensitivity')
    plt.close(fig)
    print(f'F3a/F3b: 325 subjects; tipping point {tip:.3f} mm')


if __name__ == '__main__':
    main()
