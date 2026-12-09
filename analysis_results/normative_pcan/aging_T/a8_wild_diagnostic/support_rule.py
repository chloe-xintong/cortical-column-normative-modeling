"""Read-only: relate extreme A8 draw cells to per-node data support in each draw. Writes into this folder only.
Usable participant at a node = finite design (thickness) and finite log-MD profile (basis-independent).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import task4, v4z
from analysis_results.normative_pcan.aging_T.a8_wild_diagnostic.diagnose import resample, N

OUT = Path(__file__).resolve().parent
A8 = OUT.parent


def main():
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')
    U = np.isfinite(ly).all(-1) & np.isfinite(c['thick'])             # 193 x 4687
    young = ~c['older']
    full_young = (U & young[:, None]).sum(0)
    dy = np.empty((N, 4687), np.int16); dt = np.empty((N, 4687), np.int16)
    absd = np.empty((N, 4687), 'f4')
    for i in range(N):
        r = resample(c, i)
        u = np.unique(r)
        uy = u[young[u]]
        dy[i] = U[uy].sum(0); dt[i] = U[u].sum(0)
        with np.load(A8 / f'a8_bootstrap/draw_{i:04d}.npz') as z:
            absd[i] = np.abs(z['delta_teq']).max(1)
    rows = []
    for k in range(1, 8):
        flag = dy < k
        rows.append(dict(rule=f'distinct usable young < {k}', cells_flagged=int(flag.sum()),
                         draws_flagged=int(flag.any(1).sum()), nodes_ever_flagged=int(flag.any(0).sum()),
                         caught_abs_gt20=int((flag & (absd > 20)).sum()), total_abs_gt20=int((absd > 20).sum()),
                         caught_abs_gt5=int((flag & (absd > 5)).sum()), total_abs_gt5=int((absd > 5).sum()),
                         max_abs_unflagged=float(absd[~flag].max())))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / 'support_rule_candidates.csv', index=False)
    # extreme cells by support
    by = pd.DataFrame({'dy': dy.ravel(), 'absd': absd.ravel()})
    g = by.groupby('dy').absd.agg(['size', 'median', lambda s: (s > 5).mean(), 'max']).head(12)
    g.columns = ['cells', 'median_abs', 'share_abs_gt5', 'max_abs']
    g.to_csv(OUT / 'abs_delta_by_distinct_young.csv')
    nodes_low = np.flatnonzero(full_young < 10)
    (OUT / 'support_summary.json').write_text(json.dumps({
        'nodes_with_full_sample_usable_young_lt10': int(len(nodes_low)),
        'full_sample_usable_young_distribution': {str(q): float(np.quantile(full_young, q)) for q in (0, .001, .01, .05, .5)},
    }, indent=1))
    print(tab.to_string(index=False)); print(g.round(3).to_string())
    print((OUT / 'support_summary.json').read_text())


if __name__ == '__main__':
    main()
