import numpy as np
import pytest

from analysis_results.figure6_modeling.task4 import (
    column_deviation, depth_logpdf, edge_graph, fit_profiles, geodesic_distances,
    kernel_weights, pool_fit, predict_depths,
)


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
