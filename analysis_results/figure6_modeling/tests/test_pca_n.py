import numpy as np

from analysis_results.figure6_modeling import pca_n


def test_basis_orthonormal_sign_and_variance():
    rng = np.random.default_rng(0)
    load = np.linspace(1, 2, 21)
    x = rng.normal(size=(30, 50, 1)) * load + rng.normal(scale=.05, size=(30, 50, 21))
    x[0, 0] = np.nan
    P, frac = pca_n.pca_basis(x - np.nanmean(x, 0))
    assert np.allclose(P.T @ P, np.eye(3), atol=1e-10)
    assert (P.sum(0) > 0).all()
    assert frac[0] > .9 and np.isclose(frac.sum(), 1)


def test_projection_residual_zero_in_span():
    P = np.linalg.qr(np.random.default_rng(1).normal(size=(21, 3)))[0]
    mu = np.ones(21)
    x = mu + P @ np.array([1., -2., .5])
    assert np.allclose(pca_n.proj_residual(x, mu, P), 0, atol=1e-20)
