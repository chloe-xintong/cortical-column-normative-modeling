"""Post hoc BH-FDR on six existing spin-test families (posthoc_fdr_note.md). Reads saved spin p; writes *_with_q.csv."""
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
FILES = ['normative_pcan/aging_T/a9_correlations.csv', 'figure6_modeling/outputs/r9_node_strata/correlations.csv',
         'figure6_modeling/outputs/v2_simulation/posthoc/bc_spatial_correlations.csv',
         'figure6_modeling/outputs/v2_simulation/posthoc/f_geometry_controlled_correlations.csv',
         'figure6_modeling/outputs/surface_csf/b3_correlations.csv', 'figure6_modeling/outputs/surface_csf/b3_partial_sulc.csv']
SIZES = [18, 12, 12, 16, 10, 5]

for f, n in zip(FILES, SIZES):
    d = pd.read_csv(HERE / f)
    assert len(d) == n and d.spin_p.notna().all(), f
    d['q_BH_posthoc'] = multipletests(d.spin_p, method='fdr_bh')[1]
    d['q_note'] = 'post hoc BH within this file (posthoc_fdr_note.md); spin p from 1,000 rotations, not re-run'
    out = HERE / f.replace('.csv', '_with_q.csv')
    d.to_csv(out, index=False)
    print(f'== {f}: n={n}, at floor {int((d.spin_p.round(9) == round(1 / 1001, 9)).sum())}, '
          f'min q {d.q_BH_posthoc.min():.4f}, q<.05 {int((d.q_BH_posthoc < .05).sum())}')
    print(d.drop(columns='q_note').round(4).to_string(index=False))
