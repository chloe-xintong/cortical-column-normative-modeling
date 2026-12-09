import numpy as np

from analysis_results.figure6_modeling.delta_consistency import correlation, icc_agreement


def test_correlation_uses_pairwise_finite_observations():
    assert np.isclose(correlation(np.array([1., 2., np.nan, 4.]), np.array([2., 4., 10., 8.])), 1)
    assert np.isnan(correlation(np.ones(4), np.arange(4)))


def test_icc_absolute_agreement_penalizes_bias():
    a = np.array([1., 2., 3.])
    assert np.isclose(icc_agreement(a, a), 1)
    assert np.isclose(icc_agreement(a, a + 1), 2 / 3)
