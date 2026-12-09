"""1,000 subject-bootstrap refits of A8 Z2 log-variance age slopes in fixed PC space."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import task4, v4z

N_DRAW = 1000
SEED = 20261209


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    c = v4z.cohort(False)
    assert len(c['ids']) == 193 and np.sum(~c['older']) == 37
    basis = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv')[
        ['PC1', 'PC2', 'PC3']].to_numpy(float)
    assert basis.shape == (21, 3)
    basis[:, 1] *= -1  # A8 orientation: positive PC2 means outer > inner.
    ly = task4.transform_profiles(c['y'], 'log')
    scores = ly @ basis
    knots = v4z.spline_knots(c['age'])
    young = np.flatnonzero(~c['older'])
    older = np.flatnonzero(c['older'])
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([
        rng.choice(young, size=(N_DRAW, len(young)), replace=True),
        rng.choice(older, size=(N_DRAW, len(older)), replace=True)], axis=1)
    np.savez_compressed(HERE / 'indices.npz', indices=draws, subject_ids=c['ids'])
    def fit(rows):
        return v4z.fit_candidate(scores[rows], v4z.design(c, rows, 'Z2', knots),
                                 c['age'][rows], c['weights'], hetero=True, scale='raw')['gamma']
    point = np.nanmedian(fit(np.arange(len(c['ids']))), axis=0)
    done_path = HERE / 'draw_medians.csv'
    if done_path.exists():
        done = pd.read_csv(done_path)
        assert np.array_equal(done.draw.to_numpy(), np.arange(len(done)))
    else:
        done = pd.DataFrame(columns=['draw', 'PC1', 'PC2', 'PC3'])
    start = time.time()
    with done_path.open('a') as f:
        if len(done) == 0:
            f.write('draw,PC1,PC2,PC3\n')
        for b in range(len(done), N_DRAW):
            med = np.nanmedian(fit(draws[b]), axis=0)
            assert med.shape == (3,) and np.isfinite(med).all()
            f.write(f'{b},{med[0]:.17g},{med[1]:.17g},{med[2]:.17g}\n')
            if b % 25 == 0:
                f.flush()
                print(f'draw {b}/{N_DRAW}; elapsed {time.time()-start:.1f}s', flush=True)
    out = pd.read_csv(done_path)
    assert len(out) == N_DRAW and np.array_equal(out.draw, np.arange(N_DRAW))
    rows = []
    for j, name in enumerate(('PC1','PC2','PC3')):
        z = out[name].to_numpy(float)
        rows.append(dict(component=name, point_median=float(point[j]), ci95_low=float(np.percentile(z, 2.5)),
                         ci95_high=float(np.percentile(z, 97.5)), bootstrap_median=float(np.median(z)),
                         bootstrap_sd=float(np.std(z, ddof=1)), n_draws=N_DRAW))
    pd.DataFrame(rows).to_csv(HERE / 'gamma_median_ci.csv', index=False)
    (HERE / 'metadata.json').write_text(json.dumps({
        'seed': SEED, 'draws': N_DRAW, 'resampling': 'independent within 37 young and 156 older CN; participants are units',
        'basis': 'frozen pca_n/basis_loadings.csv, A8 PC2 sign',
        'spline_knots': knots.tolist(), 'spline_knots_fixed': True,
        'cohort_n': len(c['ids']), 'node_n': scores.shape[1],
        'target': 'median across ico4 nodes of Z2 gamma for each PC',
        'elapsed_seconds_this_run': time.time()-start}, indent=2) + '\n')
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__': main()
