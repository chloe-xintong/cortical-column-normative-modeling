"""A10 amendment 4 (post hoc): per-atlas BH within atlas x step families; reads amendment3_spin10k.csv only."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parents[1]
BASE = ('depth_contrast', 'fig3_gradient', 'fig3_boundaries_middle')


def main():
    d = pd.read_csv(HERE / 'amendment3_spin10k.csv')
    d['p_used'] = np.where(d.rerun_10000, d.p_spin_10000, d.p_spin_1000)
    d['step'] = np.where(d.outcome.isin(BASE), 'step2', 'step3')
    d['analysis'] = np.where(d.family == 'primary64', 'primary', d.source)
    d['family_id'] = d.analysis + '|' + d.step + '|' + d.atlas
    d['family_size'] = d.groupby('family_id').p_used.transform('size')
    d['q_per_atlas'] = d.groupby('family_id').p_used.transform(lambda p: multipletests(p, method='fdr_bh')[1])
    assert (d[d.family == 'primary64'].groupby('family_id').size().sort_index().to_dict() ==
            {'primary|step2|economo': 6, 'primary|step2|layer_iv': 12, 'primary|step2|mesulam': 6,
             'primary|step3|economo': 10, 'primary|step3|layer_iv': 20, 'primary|step3|mesulam': 10})
    out = d[['analysis', 'family_id', 'family_size', 'level', 'outcome', 'atlas', 'test', 'metric', 'estimate',
             'p_spin_1000', 'p_spin_10000', 'p_used', 'q_1000', 'q_with_10000', 'q_per_atlas']].rename(
        columns={'q_1000': 'q_prespecified_1000', 'q_with_10000': 'q_family_with_10000'})
    out = out.sort_values(['analysis', 'family_id', 'p_used'])
    out.to_csv(HERE / 'amendment4_per_atlas_q.csv', index=False)
    print(out.groupby('family_id').agg(n=('p_used', 'size'), min_q=('q_per_atlas', 'min'),
                                       n_q05=('q_per_atlas', lambda q: int((q < .05).sum()))).to_string())
    print(out[out.q_per_atlas < .05].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
