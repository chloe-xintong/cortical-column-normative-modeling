"""Depth-count series 21 -> 11 -> 6 -> 5 -> 3 with the R6 folds, preprocessing and ridge fit (as run_depth_series.py).

New sets (6 depths = run_depth_series.DEPTH_IDX_6, already run; 21 = R-col-full in R6):
  11: every other depth (0, 2, ..., 20);  5: 0, 5, 10, 15, 20;  3: 0, 10, 20.
Output: oof_depth_counts/pts<n>/repeat_XX.csv (existing outputs untouched).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'analysis_results/validation_pre_nm/task3/scripts'))
from pre_common import SOURCE, cohort, fit_kernel_set, transform, CFG  # noqa: E402

SETS = {11: list(range(0, 21, 2)), 5: [0, 5, 10, 15, 20], 3: [0, 10, 20]}


def main():
    c = cohort()
    column = np.asarray(np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')[c.source_row_index]).reshape(len(c), -1, 21)
    assert column.shape == (193, 4687, 21)
    for k, idx in SETS.items():
        pts = column[:, :, idx].reshape(len(c), -1)
        assert np.isfinite(pts).any(axis=0).all()
        name = f'R-col-pts-{k}'
        def kernel(cov, train, pts=pts, name=name):
            z = transform(pts, cov, train)
            return {name: z @ z.T}, np.array([])
        out = HERE / 'oof_depth_counts' / f'pts{k}'
        out.mkdir(parents=True, exist_ok=True)
        for repeat in range(CFG['cv']['repeats']):
            path = out / f'repeat_{repeat:02d}.csv'
            if path.exists():
                continue
            frames = [fit_kernel_set(c, repeat, a, kernel)[0] for a in ['primary', 'thickness_adjusted']]
            pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print('done', k, flush=True)


if __name__ == '__main__':
    main()
