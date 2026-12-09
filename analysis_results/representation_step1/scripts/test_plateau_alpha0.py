"""Minimum-norm correctness in low/high dimension and rank-deficient cases."""
import unittest
import numpy as np
from scipy.linalg import lstsq
from run_plateau_alpha0 import minimum_norm,compare_fit
from run_depth2080 import transform


class MinimumNormTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(20261202)
        self.cov=np.column_stack([np.ones(36),self.rng.normal(size=(36,2))])
        self.y=self.rng.normal(size=36);self.train=np.arange(28);self.test=np.arange(28,36)

    def check_svd(self,x):
        z=transform(x,self.cov,self.train)
        beta=np.linalg.lstsq(self.cov[self.train],self.y[self.train],rcond=None)[0]
        response=self.y[self.train]-self.cov[self.train]@beta
        coefficients,_,rank,_=lstsq(z[self.train],response,cond=1e-12,lapack_driver='gelsd')
        expected=self.cov[self.test]@beta+z[self.test]@coefficients
        observed,info=minimum_norm(z@z.T,self.y,self.cov,self.train,self.test)
        np.testing.assert_allclose(observed,expected,atol=1e-10,rtol=0)
        self.assertEqual(info['rank'],rank)
        self.assertTrue(info['rank_stable_0p1_to_100x'])
        changed=self.y.copy();changed[self.test]+=1000
        again,_=minimum_norm(z@z.T,changed,self.cov,self.train,self.test)
        np.testing.assert_array_equal(again,observed)

    def test_underparameterized_svd(self):self.check_svd(self.rng.normal(size=(36,8)))
    def test_overparameterized_svd(self):self.check_svd(self.rng.normal(size=(36,60)))
    def test_rank_deficient_svd(self):
        x=self.rng.normal(size=(36,4));self.check_svd(np.column_stack([x,x,2*x]))
    def test_zero_features(self):self.check_svd(np.zeros((36,5)))

    def test_plateau_flags_do_not_require_exact_float_identity(self):
        x=self.rng.normal(size=(36,60));z=transform(x,self.cov,self.train)
        config={'relative_mse_tolerance':1e-6,'prediction_tolerance_years':1e-3}
        _,_,_,info=compare_fit(z@z.T,self.y,self.cov,self.train,self.test,config)
        self.assertTrue(info['zero_matches_floor'])
        self.assertLess(info['zero_vs_floor_prediction_max_difference'],1e-3)


if __name__=='__main__':unittest.main()
