"""Reproduce R6 full-column OOF predictions using its model functions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'analysis_results/validation_pre_nm/task3/scripts'))
from pre_common import SOURCE, cohort, covariates, splits, select_alpha, CFG, transform, ridge_predictions


def main():
    c = cohort()
    source = np.load(SOURCE / 'ico4_log.npy', mmap_mode='r')
    column = np.asarray(source[c.source_row_index]).reshape(len(c), -1, 21)
    assert column.shape == (193, 4687, 21)
    y = c.age_at_scan.to_numpy(float)
    cov = covariates(c, 'primary')
    rows = []
    for repeat in range(CFG['cv']['repeats']):
      for fold in range(CFG['cv']['outer_folds']):
        tr, te, inner = splits(c, repeat, fold)
        def kernel(train):
            z = transform(column, cov, train).reshape(len(c), -1)
            return z @ z.T
        ik = [kernel(it) for it, _ in inner]
        outer = kernel(tr)
        def losses(grid):
            total = np.zeros(len(grid))
            for (it, iv), mat in zip(inner, ik):
                pred, _ = ridge_predictions(mat, y, cov, it, iv, grid)
                total += ((pred-y[iv,None])**2).sum(0)
            return total/len(tr)
        alpha, ext, boundary, _ = select_alpha(losses)
        pred, _ = ridge_predictions(outer, y, cov, tr, te, [alpha])
        baseline = cov[te] @ np.linalg.lstsq(cov[tr], y[tr], rcond=None)[0]
        rows.extend((repeat, sid, float(p), float(y[k]), float(baseline[j]))
                    for j,(k,sid,p) in enumerate(zip(te,c.subject_id.iloc[te],pred[:,0])))
        print(f'repeat={repeat} fold={fold} alpha={alpha} edge={boundary}', flush=True)
    new = pd.DataFrame(rows, columns=['repeat','subject_id','prediction','age','baseline_prediction']).set_index(['repeat','subject_id']).sort_index()
    old_path = REPO / 'analysis_results/validation_pre_nm/task3/summary/representations/all_oof_predictions.csv'
    old = pd.read_csv(old_path)
    old = old[(old.analysis=='primary') & (old.representation=='R-col-full')].set_index(['repeat','subject_id']).sort_index()
    assert new.index.equals(old.index)
    diff = float(np.max(np.abs(new.prediction.to_numpy()-old.prediction.to_numpy())))
    age=c.set_index('subject_id').loc[new.index.get_level_values('subject_id'),'age_at_scan'].to_numpy(float)
    assert np.array_equal(new.age.to_numpy(),age)
    subject=new.assign(se=(new.prediction-new.age)**2,base_se=(new.baseline_prediction-new.age)**2).groupby(level='subject_id')[['se','base_se']].mean()
    delta=float((subject.base_se-subject.se).mean()/np.var(c.age_at_scan.to_numpy(float)))
    stored=0.5598431312796053
    result = {'repeats': 20, 'n_subjects': len(c), 'max_absolute_oof_difference': diff,
              'delta_r2':delta,'stored_delta_r2':stored,
              'passed': diff < 1e-8 and round(delta,6)==round(stored,6)}
    (HERE / 'reproduction_check.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result, flush=True)
    assert result['passed'], 'R6 full-column OOF reproduction failed'

if __name__ == '__main__':
    main()
