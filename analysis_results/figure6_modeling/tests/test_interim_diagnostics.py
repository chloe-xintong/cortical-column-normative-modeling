import numpy as np
import pandas as pd

from analysis_results.figure6_modeling.delta_tail_diagnostic import disagreement, paired_correlations
from analysis_results.figure6_modeling.interim_ad import loo
from analysis_results.figure6_modeling.task2 import gaussian
from analysis_results.figure6_modeling.warp_loo_smoke import diagnostic_tables


def test_closed_form_matches_explicit_retraining():
    rng = np.random.default_rng(27)
    y = rng.lognormal(-8, .2, 24)
    x = np.column_stack([np.ones(24), np.arange(24) % 2, rng.normal(size=24)])
    for log in (False, True):
        expected = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            expected.append(gaussian(y[keep], x[keep], y[i], x[i], log))
        np.testing.assert_allclose(np.column_stack(loo(y, x, log)), expected, atol=1e-10, rtol=0)


def test_leverage_correction_and_tail_bins():
    residual = np.array([1, 2, 3, 4, 5.])
    h = np.array([0.2, 0.7, 0.3, 0.9, 0.8])
    _, adjusted, change, n = paired_correlations(residual / (1 + h), residual, h)
    assert n == 5 and change > 0
    np.testing.assert_allclose(adjusted, 1)
    bins, diff, aligned, disagree = disagreement(np.array([-3., 2., np.nan]), np.array([-1., 3., 2.]))
    assert bins.tolist() == [6, 4] and disagree.tolist() == [True, True]
    assert diff.tolist() == [2., 1.] and aligned.tolist() == [-2., 1.]


def test_hybrid_reports_missed_exact_extremes(tmp_path):
    scores = pd.DataFrame({
        "depth": [0, 7, 14], "fixed_warp_z": [1.4, 1.6, 3.0], "exact_z": [2.1, 2.2, 1.1],
        "convergence_warning": [False, True, False], "exact_fit_warnings": ["", "retry", ""],
    })
    scores["absolute_error"] = (scores.fixed_warp_z - scores.exact_z).abs()
    diagnostic_tables(scores, tmp_path)
    summary = pd.read_csv(tmp_path / "hybrid_classification.csv").iloc[0]
    assert summary.n_refit == 2 and summary.false_negative == 1 and summary.false_positive == 0
