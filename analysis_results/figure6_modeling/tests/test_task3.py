import numpy as np

from analysis_results.figure6_modeling.task3 import (
    diagnostics,
    equally_weighted_covariance,
    fixed_basis,
    residual_profiles,
)


def test_residual_profiles_on_both_scales():
    rng = np.random.default_rng(3)
    sex = np.arange(18) % 2
    thickness = rng.normal(2.5, .2, len(sex))
    design = np.column_stack([np.ones(len(sex)), sex, thickness])
    y = np.exp(design @ rng.normal(size=(3, 21)) + .1 * rng.normal(size=(len(sex), 21)))
    y[0, 2] = np.nan
    for scale in ("raw", "log"):
        residual = residual_profiles(y, sex, thickness, scale)
        assert np.isnan(residual[0]).all()
        np.testing.assert_allclose(design[1:].T @ residual[1:], 0, atol=1e-10)


def test_covariance_uses_equal_total_participant_weight():
    profiles = np.array([[[-2.], [np.nan]], [[2.], [4.]]])
    np.testing.assert_allclose(equally_weighted_covariance(profiles), [[6.75]])


def test_fixed_basis_matches_residual_pca_on_its_own_span():
    rng = np.random.default_rng(1)
    loadings = np.linalg.qr(np.column_stack([np.ones(21), rng.normal(size=(21, 20))]))[0]
    basis = fixed_basis(np.column_stack([loadings[:, 1:], loadings[:, 0]]))
    profiles = rng.normal(size=(37, 4, 4)) @ basis.T
    summary, _, node_table, angles, corr, _ = diagnostics(profiles, basis, range(4))
    assert summary["r2_recommendation"] == "fig3_basis"
    np.testing.assert_allclose(summary["fig3_relative_efficiency"], 1)
    np.testing.assert_allclose(node_table.fig3_basis_fraction, 1)
    np.testing.assert_allclose(angles, 0, atol=1e-10)
    np.testing.assert_allclose(np.diag(corr), 1)
