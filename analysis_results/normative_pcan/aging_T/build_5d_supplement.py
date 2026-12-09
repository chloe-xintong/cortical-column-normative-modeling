"""Join frozen A8 DK inference to descriptive V2 DK simulated fractions."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V2 = ROOT / 'analysis_results/figure6_modeling/outputs/v2_simulation/posthoc/b_node_maps.csv'
MASK = ROOT / 'analysis_results/figure6_modeling/outputs/depth_contrast_r9/node_mask.csv'


def main():
    a8 = pd.read_csv(HERE / 'a8_dk68_inference.csv')
    assert len(a8) == 204 and a8.region.nunique() == 68
    nodes = pd.read_csv(MASK)[['node_index', 'hemisphere', 'template_label_name', 'in_mask']]
    maps = pd.read_csv(V2)
    assert len(maps) == 4517 and maps.node_index.is_unique
    maps = maps.merge(nodes, on='node_index', validate='one_to_one')
    assert maps.in_mask.all()
    maps['region'] = maps.hemisphere + '_' + maps.template_label_name
    rows = []
    for (region, pc), row in a8.set_index(['region', 'pc']).iterrows():
        sub = maps.loc[maps.region.eq(region)]
        obs = sub[f'PC{pc}_delta_teq_obs'].to_numpy(float)
        sim = sub[f'PC{pc}_delta_teq_sim'].to_numpy(float)
        valid = np.isfinite(obs) & np.isfinite(sim)
        n = int(valid.sum())
        obs_mean = float(obs[valid].mean()) if n else np.nan
        sim_mean = float(sim[valid].mean()) if n else np.nan
        fraction = sim_mean / obs_mean if n and obs_mean != 0 else np.nan
        reason = '' if np.isfinite(fraction) else ('no paired V2 nodes' if not n else 'zero V2 observed mean')
        rows.append(dict(region=region, pc=pc, delta_T_equivalent=row.delta_T_equivalent,
                         ci95_low=row.ci95_low, ci95_high=row.ci95_high, q_BH_204=row.q_BH_204,
                         v2_n_nodes=n, v2_obs_delta_T_equivalent=obs_mean,
                         v2_sim_delta_T_equivalent=sim_mean, v2_simulated_fraction=fraction,
                         v2_fraction_missing_reason=reason))
    out = pd.DataFrame(rows)
    assert len(out) == 204 and out[['region', 'pc']].duplicated().sum() == 0
    out.to_csv(HERE / 'supplement_5d_dk68_pc123.csv', index=False, na_rep='')
    print(f'Wrote {len(out)} rows; V2 fractions present: {out.v2_simulated_fraction.notna().sum()}')


if __name__ == '__main__':
    main()
