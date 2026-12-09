import numpy as np
import pytest

from analysis_results.figure6_modeling.task4 import (
    column_deviation, depth_logpdf, edge_graph, fit_profiles, geodesic_distances,
    kernel_weights, log_variance_bias, pool_fit, pool_with_weights, predict_depths,
)
from scipy.sparse import eye


def example_graph():
    return edge_graph(np.array([[0, 1], [1, 2]]),
                      np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0], [0, 0, 0]]),
                      ["lh", "lh", "lh", "rh"])


def test_dijkstra_kernel_uses_white_edge_length_and_hemisphere():
    graph = example_graph()
    np.testing.assert_equal(geodesic_distances(graph, [0]), [[0., 3., 7., np.inf]])
    w = kernel_weights(graph, 2., [0]).toarray()[0]
    np.testing.assert_allclose(w, [1., np.exp(-1.125), 0., 0.])
    np.testing.assert_equal(kernel_weights(graph, 0).toarray(), np.eye(4))
    with pytest.raises(ValueError, match="cross-hemisphere"):
        edge_graph([[0, 1]], [[0, 0, 0], [3, 0, 0]], ["lh", "rh"])


@pytest.mark.parametrize("scale", ["raw", "log"])
def test_zero_bandwidth_and_full_basis_equivalence(scale):
    rng = np.random.default_rng(133)
    n = 37
    sex = np.broadcast_to((np.arange(n) % 2)[:, None], (n, 4))
    thickness = rng.uniform(1.5, 3.0, (n, 4))
    x = np.stack([np.ones((n, 4)), sex, thickness], axis=-1)
    responses = 0.002 + 0.00003 * rng.normal(size=(n, 4, 21)) + 1e-4 * x[..., 2, None]
    u, _ = np.linalg.qr(rng.normal(size=(21, 21)))
    graph = example_graph()
    fit = fit_profiles(responses, x, scale)
    fit_pca = fit_profiles(responses, x, scale, u)
    fit_partial = fit_profiles(responses, x, scale, u[:, :4])
    for model in (fit, fit_pca, fit_partial):
        assert pool_fit(model, graph, 0) is model
        for a, b in zip(predict_depths(model, x),
                        predict_depths(pool_fit(model, graph, 0), x), strict=True):
            np.testing.assert_array_equal(a, b)
        assert np.isfinite(depth_logpdf(responses, model, x)).all()
    np.testing.assert_allclose(predict_depths(fit, x)[0], predict_depths(fit_pca, x)[0],
                               atol=1e-10, rtol=0)
    d2, z = column_deviation(responses, fit_partial, x)
    assert d2.shape == (n, 4)
    assert np.isfinite(z).all()
    pooled = pool_fit(fit, graph, 3)
    np.testing.assert_array_equal(pooled.beta[..., 0], fit.beta[..., 0])
    np.testing.assert_allclose(pooled.beta[-1], fit.beta[-1], rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(pooled.beta[:-1, :, 1:] - fit.beta[:-1, :, 1:])) > 0
    assert np.max(np.abs(pooled.variance[:-1] - fit.variance[:-1])) > 0
    assert np.any(pool_fit(fit, graph, 3, pool_intercept=True).beta[:-1, :, 0] != fit.beta[:-1, :, 0])


def simulated(seed=7, n=37, nodes=4, missing=True):
    rng = np.random.default_rng(seed)
    sex = np.broadcast_to((np.arange(n) % 2)[:, None], (n, nodes))
    thickness = rng.uniform(1.5, 3.0, (n, nodes))
    x = np.stack([np.ones((n, nodes)), sex, thickness], axis=-1)
    y = np.exp(-7 + 0.05 * rng.normal(size=(n, nodes, 21)) + 0.1 * x[..., 2, None]
               + 0.02 * rng.normal(size=(1, nodes, 21)))
    if missing:
        y[:3, 1] = np.nan       # node-specific training rows
    return x, y


def test_centred_fit_matches_uncentred_predictions():
    x, y = simulated()
    for basis in (None, np.linalg.qr(np.random.default_rng(1).normal(size=(21, 4)))[0]):
        a = predict_depths(fit_profiles(y, x, "log", basis), x)
        b = predict_depths(fit_profiles(y, x, "log", basis, centered=True), x)
        for u, v in zip(a, b, strict=True):
            np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("pool_intercept", [False, True])
def test_zero_bandwidth_equals_m00_for_both_intercept_options(pool_intercept):
    x, y = simulated()
    m00 = predict_depths(fit_profiles(y, x, "log"), x)
    fit = fit_profiles(y, x, "log", centered=True)
    pooled = pool_fit(fit, example_graph(), 0, pool_intercept)
    for u, v in zip(m00, predict_depths(pooled, x), strict=True):
        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)
    # Identity kernel exercises the pooling code path itself.
    identity = pool_with_weights(fit, eye(4, format="csr"), pool_intercept, "none")
    for u, v in zip(m00, predict_depths(identity, x), strict=True):
        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)


def test_unpooled_intercept_predicts_local_mean_at_local_covariate_mean():
    x, y = simulated()
    fit = fit_profiles(y, x, "log", centered=True)
    weights = kernel_weights(example_graph(), 3.)
    pooled = pool_with_weights(fit, weights, pool_intercept=False)
    assert np.max(np.abs(pooled.beta[:3, :, 1:] - fit.beta[:3, :, 1:])) > 0
    logy = np.log(y)
    valid = np.isfinite(logy).all(axis=-1)
    xbar = np.stack([np.nanmean(np.where(valid[..., None], x, np.nan), axis=0)])
    ybar = np.nanmean(logy, axis=0)
    np.testing.assert_allclose(predict_depths(pooled, xbar)[0][0], ybar, rtol=0, atol=1e-12)
    # Uncentred legacy behaviour does not satisfy this.
    legacy = pool_with_weights(fit_profiles(y, x, "log"), weights, False, "none")
    assert np.max(np.abs(predict_depths(legacy, xbar)[0][0] - ybar)) > 1e-6


def test_pooled_intercept_is_kernel_mean_of_local_means():
    x, y = simulated(missing=False)
    fit = fit_profiles(y, x, "log", centered=True)
    weights = kernel_weights(example_graph(), 3.)
    pooled = pool_with_weights(fit, weights, pool_intercept=True)
    w = weights.toarray()
    ybar = np.log(y).mean(axis=0)
    np.testing.assert_allclose(pooled.beta[..., 0], (w @ ybar) / w.sum(1, keepdims=True), atol=1e-12)
    xbar = fit.center[..., 1:]
    np.testing.assert_allclose(xbar, np.broadcast_to(x[..., 1:].mean(0)[:, None], xbar.shape))


def test_digamma_variance_correction():
    x, y = simulated()
    fit = fit_profiles(y, x, "log", centered=True)
    identity = eye(4, format="csr")
    corrected = pool_with_weights(fit, identity, variance_correction="digamma")
    raw = pool_with_weights(fit, identity, variance_correction="none")
    np.testing.assert_allclose(raw.variance, fit.variance, rtol=1e-12)
    np.testing.assert_allclose(corrected.variance, fit.variance * np.exp(-log_variance_bias(fit.df)),
                               rtol=1e-12)
    np.testing.assert_allclose(np.exp(-log_variance_bias(33.)), 1 / 0.9699, rtol=1e-4)
    with pytest.raises(ValueError):
        pool_with_weights(fit, identity, variance_correction="bogus")
