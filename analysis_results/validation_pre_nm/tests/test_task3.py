import sys,tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task3/scripts'))
from pre_common import *
from run_models import representation_kernels

class Task3Tests(unittest.TestCase):
    def test_alpha_expansion_limits(self):
        a,ext,boundary,h=select_alpha(lambda g:np.log10(g)+100)
        self.assertAlmostEqual(a,1e-5);self.assertEqual(ext,2);self.assertTrue(boundary)
        a,ext,boundary,h=select_alpha(lambda g:(np.log10(g)-.5)**2)
        self.assertAlmostEqual(a,10**.5);self.assertEqual(ext,0);self.assertFalse(boundary)
        a,ext,boundary,h=select_alpha(lambda g:-np.log10(g)+100)
        self.assertAlmostEqual(a,1e5);self.assertEqual(ext,2)

    def test_kernel_and_identity(self):
        from scipy.linalg import eigh
        rng=np.random.default_rng(12);x=rng.normal(size=(28,5,21));reg=x[:,:2,:];x[0,1,0]=np.nan
        cov=np.column_stack([np.ones(28),rng.normal(size=28)]);train=np.arange(22);test=np.arange(22,28)
        k,f=representation_kernels(x,reg,cov,train)
        self.assertEqual(set(k),set(NAMES));np.testing.assert_array_equal(k['R-col-full'],k['R-col-pca-full'])
        z=transform(x,cov,train);p=z[train].reshape(-1,21);_,basis=eigh(p.T@p/len(p));projected=(z@basis).reshape(28,-1)
        kp=projected@projected.T;y=rng.normal(size=28)
        a,_=ridge_predictions(k['R-col-full'],y,cov,train,test,[1])
        b,_=ridge_predictions(kp,y,cov,train,test,[1]);np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
        changed=x.copy();changed[test]*=100
        kk,_=representation_kernels(changed,reg,cov,train)
        np.testing.assert_allclose(kk['R-col-pca-3'][np.ix_(train,train)],k['R-col-pca-3'][np.ix_(train,train)],atol=1e-9,rtol=0)

    def test_row_view_streaming(self):
        rng=np.random.default_rng(9);a=rng.normal(size=(25,42));a[0,0]=np.nan;rows=np.r_[0:12,14:25]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.npy';np.save(p,a);x=Rows(p,rows);cov=np.ones((len(rows),1));tr=np.arange(18)
            z=transform(a[rows],cov,tr)
            np.testing.assert_allclose(streaming_kernel(x,cov,tr,chunk=13),z@z.T,atol=1e-10,rtol=0)

    def test_age_stratification_and_cohort(self):
        c=cohort();self.assertEqual(len(c),193);self.assertNotIn('D0343',set(c.subject_id))
        self.assertEqual(len(cohort('addback')),195)
        for repeat in [0,19]:
            seen=[]
            for fold in range(5):
                tr,te,inner=splits(c,repeat,fold);seen.extend(te)
                self.assertFalse(set(tr)&set(te));self.assertEqual(set(age_bins(c.age_at_scan)[te]),set(range(5)))
                for it,iv in inner:self.assertFalse(set(it)&set(iv));self.assertEqual(set(it)|set(iv),set(tr))
            self.assertEqual(sorted(seen),list(range(len(c))))

if __name__=='__main__':unittest.main()
