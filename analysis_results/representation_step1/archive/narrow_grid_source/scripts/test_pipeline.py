"""Numerical identity, fold isolation, and dual-vs-primal regression tests."""
import unittest
import numpy as np
from scipy.linalg import eigh
from sklearn.linear_model import Ridge
from run_analysis import transform, kernels, ridge_predictions


class PipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.x = rng.normal(size=(40, 4, 21))
        self.r = rng.normal(size=(40, 3, 21))
        self.c = np.column_stack([np.ones(40), rng.normal(size=(40, 3))])
        self.y = rng.normal(size=40)
        self.train, self.test = np.arange(30), np.arange(30, 40)

    def test_full_pca_explicit_prediction_identity(self):
        z = transform(self.x, self.c, self.train)
        profiles = z[self.train].reshape(-1, 21)
        _, u = eigh(profiles.T @ profiles)
        np.testing.assert_allclose(u.T@u, np.eye(21), atol=1e-8)
        full, projected = z.reshape(40, -1), (z@u).reshape(40, -1)
        nuisance = np.linalg.lstsq(self.c[self.train], self.y[self.train], rcond=None)[0]
        residual = self.y-self.c@nuisance
        for alpha in [1e-3, 1., 1e3]:
            a = Ridge(alpha=alpha, fit_intercept=False, solver='cholesky').fit(full[self.train], residual[self.train])
            b = Ridge(alpha=alpha, fit_intercept=False, solver='cholesky').fit(projected[self.train], residual[self.train])
            np.testing.assert_allclose(a.predict(full[self.test]), b.predict(projected[self.test]), atol=1e-10, rtol=0)

    def test_heldout_features_cannot_change_training_transform_or_basis(self):
        before, frac, _ = kernels(self.x, self.r, self.c, self.train)
        changed = self.x.copy()
        changed[self.test] *= 10000
        after, frac2, _ = kernels(changed, self.r, self.c, self.train)
        np.testing.assert_allclose(frac, frac2, atol=0, rtol=0)
        for name in before:
            np.testing.assert_allclose(before[name][np.ix_(self.train, self.train)], after[name][np.ix_(self.train, self.train)], atol=1e-10)

    def test_training_pca_matches_independent_svd(self):
        matrices, fraction, _ = kernels(self.x, self.r, self.c, self.train)
        z = transform(self.x, self.c, self.train)
        _, singular, vt = np.linalg.svd(z[self.train].reshape(-1,21), full_matrices=False)
        expected = np.cumsum(singular**2)/np.sum(singular**2)
        np.testing.assert_allclose(fraction, expected, atol=1e-12)
        for k in range(1,5):
            scores = (z@vt[:k].T).reshape(40,-1)
            np.testing.assert_allclose(matrices[f'R-col-pca-{k}'], scores@scores.T, atol=1e-10)

    def test_dual_matches_primal_and_heldout_outcome_isolation(self):
        z = transform(self.x, self.c, self.train).reshape(40, -1)
        beta = np.linalg.lstsq(self.c[self.train], self.y[self.train], rcond=None)[0]
        for alpha in [1e-3, 1., 1e3]:
            expected = Ridge(alpha=alpha, fit_intercept=False, solver='cholesky').fit(z[self.train], self.y[self.train]-self.c[self.train]@beta)
            observed, _ = ridge_predictions(z@z.T, self.y, self.c, self.train, self.test, [alpha])
            np.testing.assert_allclose(observed[:, 0], self.c[self.test]@beta+expected.predict(z[self.test]), atol=1e-10)
            y2 = self.y.copy()
            y2[self.test] += 10000
            again, _ = ridge_predictions(z@z.T, y2, self.c, self.train, self.test, [alpha])
            np.testing.assert_array_equal(observed, again)

    def test_imputation_training_only(self):
        x = self.x.copy()
        x[:, 0, 0] = np.nan
        x[self.train[:5], 1, 0] = np.nan
        a = transform(x, self.c, self.train)
        x[self.test] = np.nan
        b = transform(x, self.c, self.train)
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a[self.train], b[self.train])


if __name__ == '__main__':
    unittest.main()
