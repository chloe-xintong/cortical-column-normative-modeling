import numpy as np
from scipy.sparse import eye

from analysis_results.figure6_modeling import task4
from analysis_results.figure6_modeling.task5 import (
    REPEATS, grid_fits, inner_split, neg_log_density, select_bandwidth, subsample, units,
)


def test_units_cover_folds_sizes_and_repeats():
    u = units()
    assert len(u) == 5 * (3 * REPEATS + 1) == 305
    assert len(set(u)) == len(u)
    assert sum(1 for f, s, r in u if s == "all") == 5


def test_subsample_is_deterministic_and_within_pool():
    pool = np.arange(10, 135)
    a = subsample(pool, 60, 2, 7)
    assert np.array_equal(a, subsample(pool, 60, 2, 7))
    assert len(np.unique(a)) == 60 and np.isin(a, pool).all()
    assert not np.array_equal(a, subsample(pool, 60, 2, 8))
    assert np.array_equal(subsample(pool, "all", 0, 0), pool)


def test_inner_split_is_balanced():
    labels = inner_split(37, 0, 37, 0)
    assert np.bincount(labels).tolist() == [8, 8, 7, 7, 7]
    assert np.array_equal(labels, inner_split(37, 0, 37, 0))


def simulated(n=60, nodes=3, seed=2):
    rng = np.random.default_rng(seed)
    x = np.stack(np.broadcast_arrays(np.ones((n, 1)), rng.normal(size=(n, 1)),
                                     (np.arange(n) % 2)[:, None], rng.uniform(2, 3, (n, nodes))),
                 axis=-1).astype(float)
    y = np.exp(-7 + 0.05 * rng.normal(size=(n, nodes, 21)) + 0.02 * x[..., 1, None])
    return y, x


def test_zero_bandwidth_option_is_m00_and_selection_runs():
    y, x = simulated()
    weights = {8.: eye(3, format="csr")}
    fits = grid_fits(y, x, weights, (0., 8.))
    m00 = task4.fit_profiles(y, x, "log")
    np.testing.assert_allclose(neg_log_density(fits[0], y, x), neg_log_density(m00, y, x), rtol=1e-10)
    choice, scores = select_bandwidth(y, x, weights, (0., 8.), inner_split(len(y), 0, 60, 0))
    assert choice in (0, 1) and np.isfinite(scores).all()
