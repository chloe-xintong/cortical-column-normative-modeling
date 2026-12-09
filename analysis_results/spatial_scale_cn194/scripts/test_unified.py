"""Numerical and leakage checks for the high-dimensional streaming solver."""
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.linear_model import Ridge

from common import streaming_kernel, transform, ridge_predictions, splits, REPO
from summarize import centered_p, ci


class UnifiedTest(unittest.TestCase):
    def test_streaming_matches_existing_and_no_test_leakage(self):
        rng=np.random.default_rng(29)
        x=rng.normal(size=(24,105));x[rng.random(x.shape)<.1]=np.nan
        tr=np.arange(18); cov=np.column_stack([np.ones(24),rng.normal(size=(24,2))])
        x[:18,2]=np.nan  # all missing in training
        x[:,3]=4.       # constant
        reference=transform(x,cov,tr)
        k=streaming_kernel(x,cov,tr,chunk=17)
        assert_allclose(k,reference@reference.T,atol=1e-10)
        modified=x.copy();modified[18:]*=100
        km=streaming_kernel(modified,cov,tr,chunk=31)
        assert_allclose(km[np.ix_(tr,tr)],k[np.ix_(tr,tr)],atol=1e-10)
        depths=[0,1,19,20]
        ix=np.isin(np.arange(105)%21,depths)
        z=transform(x[:,ix],cov,tr)
        assert_allclose(streaming_kernel(x,cov,tr,chunk=17,depths=depths),z@z.T,atol=1e-10)

    def test_ridge_matches_primal(self):
        rng=np.random.default_rng(35)
        x=rng.normal(size=(24,50));cov=np.column_stack([np.ones(24),rng.normal(size=24)])
        tr=np.arange(18);te=np.arange(18,24);y=rng.normal(size=24)
        z=transform(x,cov,tr);beta=np.linalg.lstsq(cov[tr],y[tr],rcond=None)[0]
        pred,_=ridge_predictions(streaming_kernel(x,cov,tr,chunk=13),y,cov,tr,te,[.3,10])
        for j,a in enumerate([.3,10]):
            model=Ridge(alpha=a,fit_intercept=False,solver='svd').fit(z[tr],y[tr]-cov[tr]@beta)
            assert_allclose(pred[:,j],cov[te]@beta+model.predict(z[te]),atol=1e-10)

    def test_equivalence_tails(self):
        draws=np.linspace(-.002,.002,10000)
        self.assertLess(centered_p(draws,0,-.01,'greater'),.001)
        self.assertLess(centered_p(draws,0,.01,'less'),.001)
        shifted=draws+.02
        self.assertGreater(centered_p(shifted,.02,.01,'less'),.99)
        lower,upper=ci(draws,.9)
        self.assertGreater(lower,-.01);self.assertLess(upper,.01)

    def test_splits_disjoint_and_exhaustive(self):
        original=pd.read_csv(REPO/'analysis_results/spatial_scale_unified/outputs/inputs/cohort.csv')
        c=original[~original.subject_id.isin(['D0271','D0285'])].reset_index(drop=True)
        for repeat in range(20):
            seen=[]
            for fold in range(5):
                tr,te,inner=splits(c,repeat,fold);seen.extend(te)
                self.assertFalse(set(tr)&set(te))
                from sklearn.model_selection import KFold
                otr,ote=list(KFold(5,shuffle=True,random_state=20261202+repeat).split(original))[fold]
                keep=set(c.subject_id)
                self.assertEqual(c.subject_id.iloc[te].tolist(),[s for s in original.subject_id.iloc[ote] if s in keep])
                oi=list(KFold(5,shuffle=True,random_state=20261202+101*repeat+fold+1).split(otr))
                for (it,iv),(a,b) in zip(inner,oi):
                    self.assertEqual(c.subject_id.iloc[it].tolist(),[s for s in original.subject_id.iloc[otr[a]] if s in keep])
                    self.assertEqual(c.subject_id.iloc[iv].tolist(),[s for s in original.subject_id.iloc[otr[b]] if s in keep])
                for it,iv in inner:
                    self.assertFalse(set(it)&set(iv));self.assertEqual(set(it)|set(iv),set(tr))
            self.assertEqual(sorted(seen),list(range(194)))


if __name__=='__main__':unittest.main()
