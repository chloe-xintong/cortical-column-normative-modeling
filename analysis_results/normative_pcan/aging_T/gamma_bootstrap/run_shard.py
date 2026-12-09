"""Compute a disjoint range of fixed-seed Z2 gamma bootstrap draws."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from analysis_results.figure6_modeling import task4, v4z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--stop', type=int, required=True)
    args = ap.parse_args()
    assert 0 <= args.start < args.stop <= 1000
    c = v4z.cohort(False)
    basis = pd.read_csv(REPO / 'analysis_results/figure6_modeling/outputs/pca_n/basis_loadings.csv')[
        ['PC1', 'PC2', 'PC3']].to_numpy(float)
    basis[:, 1] *= -1
    scores = task4.transform_profiles(c['y'], 'log') @ basis
    knots = v4z.spline_knots(c['age'])
    young, older = np.flatnonzero(~c['older']), np.flatnonzero(c['older'])
    rng = np.random.default_rng(20261209)
    draws = np.concatenate([
        rng.choice(young, size=(1000, len(young)), replace=True),
        rng.choice(older, size=(1000, len(older)), replace=True)], axis=1)
    out = HERE / f'shard_{args.start:04d}_{args.stop:04d}.csv'
    if out.exists():
        done = pd.read_csv(out)
        assert np.array_equal(done.draw, np.arange(args.start, args.start + len(done)))
        offset = len(done)
    else:
        offset = 0
    t0 = time.time()
    with out.open('a') as f:
        if offset == 0:
            f.write('draw,PC1,PC2,PC3\n')
        for b in range(args.start + offset, args.stop):
            ix = draws[b]
            gamma = v4z.fit_candidate(scores[ix], v4z.design(c, ix, 'Z2', knots),
                                      c['age'][ix], c['weights'], hetero=True, scale='raw')['gamma']
            med = np.nanmedian(gamma, axis=0)
            assert med.shape == (3,) and np.isfinite(med).all()
            f.write(f'{b},{med[0]:.17g},{med[1]:.17g},{med[2]:.17g}\n')
            if b % 25 == 0:
                f.flush()
                print(f'{args.start}-{args.stop}: {b}, elapsed {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__': main()
