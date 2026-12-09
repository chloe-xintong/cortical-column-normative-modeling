import numpy as np

from analysis_results.figure6_modeling.task0 import loadings


def test_loadings_preserve_original_shape_component_order():
    rng = np.random.default_rng(11)
    profiles = rng.normal(size=(4, 80, 21))
    profiles -= profiles.mean(axis=-1, keepdims=True)
    means = profiles.mean(axis=1)
    moments = np.einsum("sni,snj->sij", profiles, profiles) / profiles.shape[1]
    vectors = loadings(means, moments)
    assert vectors.shape == (21, 21)
    variances = np.var(profiles.reshape(-1, 21) @ vectors, axis=0)
    assert np.all(np.diff(variances) <= 0)
