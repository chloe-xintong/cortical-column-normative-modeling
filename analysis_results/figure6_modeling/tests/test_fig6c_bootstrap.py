import numpy as np

from analysis_results.figure6_modeling.fig6c_bootstrap import bh, bootstrap_p, weighted_mean


def test_weighted_mean_counts_and_nan():
    v = np.array([[1., np.nan], [3., 4.], [5., 6.]])
    counts = np.array([2, 1, 0])
    np.testing.assert_allclose(weighted_mean(v, counts), [(2 + 3) / 3, 4.])


def test_bootstrap_p_two_sided():
    s = np.r_[np.full(97, 1.), np.full(3, -1.)]
    assert np.isclose(bootstrap_p(s), 0.06)
    assert bootstrap_p(np.ones(10)) == 0


def test_bh_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    # Sorted p: .01, .03, .04, .2 -> p*m/rank = .04, .06, .0533, .2 -> running min from the top.
    np.testing.assert_allclose(bh(p), [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])
