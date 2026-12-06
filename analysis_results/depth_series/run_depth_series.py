"""Run the six-depth extension with the R6 folds, preprocessing and ridge fit."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'analysis_results/validation_pre_nm/task3/scripts'))
from pre_common import SOURCE, cohort, fit_kernel_set, transform, CFG

DEPTH_IDX_6 = [0, 4, 8, 12, 16, 20]


def make_col_pts6(logmd):
    x = logmd[:, :, DEPTH_IDX_6]
    return x.reshape(x.shape[0], -1)


def main():
    c = cohort()
    source = np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')
    column = np.asarray(source[c.source_row_index]).reshape(len(c), -1, 21)
    assert column.shape == (193, 4687, 21)
    pts = make_col_pts6(column)
    assert pts.shape == (193, 28122)
    assert np.isfinite(pts).any(axis=0).all(), 'All-NaN six-depth feature'
    def kernel(cov, train):
        z = transform(pts, cov, train)
        return {'R-col-pts-6': z @ z.T}, np.array([])
    out = HERE / 'oof_six_depths'
    out.mkdir(exist_ok=True)
    for repeat in range(CFG['cv']['repeats']):
        path = out / f'repeat_{repeat:02d}.csv'
        if path.exists():
            d = pd.read_csv(path)
            assert len(d) == 2*len(c) and set(d.subject_id) == set(c.subject_id)
            continue
        frames = []
        for analysis in ['primary', 'thickness_adjusted']:
            frame, _, _, _ = fit_kernel_set(c, repeat, analysis, kernel)
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print(f'saved repeat {repeat}', flush=True)

if __name__ == '__main__':
    main()
