"""Combine disjoint gamma bootstrap shards and report percentile intervals."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import task4, v4z


def main():
    chunks = [pd.read_csv(HERE / 'draw_medians.csv')]
    chunks += [pd.read_csv(p) for p in sorted(HERE.glob('shard_*.csv'))]
    draws = pd.concat(chunks, ignore_index=True).sort_values('draw')
    assert len(draws) == 1000 and np.array_equal(draws.draw.to_numpy(), np.arange(1000))
    draws.to_csv(HERE / 'draw_medians_complete.csv', index=False)
    c = v4z.cohort(False)
    basis = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv')[
        ['PC1','PC2','PC3']].to_numpy(float)
    basis[:,1] *= -1
    scores = task4.transform_profiles(c['y'], 'log') @ basis
    knots = v4z.spline_knots(c['age'])
    full = np.arange(len(c['ids']))
    point = np.nanmedian(v4z.fit_candidate(scores, v4z.design(c, full, 'Z2', knots),
                                             c['age'], c['weights'], hetero=True, scale='raw')['gamma'], axis=0)
    rows = []
    for j, name in enumerate(('PC1','PC2','PC3')):
        z = draws[name].to_numpy(float)
        rows.append(dict(component=name, point_median=float(point[j]),
                         ci95_low=float(np.percentile(z, 2.5)), ci95_high=float(np.percentile(z, 97.5)),
                         bootstrap_median=float(np.median(z)), bootstrap_sd=float(np.std(z, ddof=1)),
                         n_draws=1000))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / 'gamma_median_ci.csv', index=False)
    (HERE / 'metadata.json').write_text(json.dumps({
        'seed': 20261209, 'draws': 1000,
        'resampling': 'independent within 37 young and 156 older CN; participants are units',
        'basis': 'frozen pca_n/basis_loadings.csv, A8 PC2 sign',
        'spline_knots': knots.tolist(), 'spline_knots_fixed': True,
        'cohort_n': len(c['ids']), 'node_n': scores.shape[1],
        'target': 'median across ico4 nodes of Z2 gamma for each PC'}, indent=2) + '\n')
    print(result.to_string(index=False))


if __name__ == '__main__': main()
