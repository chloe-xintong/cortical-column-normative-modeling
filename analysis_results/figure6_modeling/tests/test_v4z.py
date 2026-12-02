import numpy as np

from analysis_results.figure6_modeling import v4z


def test_folds_stratified_and_complete():
    age = np.r_[np.arange(28, 50), np.repeat(np.arange(50, 79), 5)].astype(float)
    f = v4z.folds(age)
    assert (f >= 0).all()
    for band, (lo, hi) in v4z.AGE_BANDS.items():
        counts = np.bincount(f[(age >= lo) & (age <= hi)], minlength=5)
        assert counts.max() - counts.min() <= 1


def test_natural_spline_linear_outside_boundary():
    age = np.linspace(20, 90, 200)
    knots = np.array([3.0, 6.0, 7.8])
    b = v4z.natural_spline(age, knots)
    assert b.shape == (200, 2)
    x = age / 10
    right = x > knots[2]
    second = np.diff(b[right, 1], 2)
    assert np.allclose(second, 0, atol=1e-10)
    assert np.allclose(b[x < knots[0], 1], 0)
