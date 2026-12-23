import unittest
import tempfile
from pathlib import Path
import numpy as np
from shared import nested_impression_subsets,build_history
from train import objective,fit_representation

class TrainingTests(unittest.TestCase):
    def test_nested_subsets(self):
        ids=list(map(str,range(100)))
        a=nested_impression_subsets(ids,seed=12);b=nested_impression_subsets(ids[::-1],seed=12)
        self.assertEqual(a,b);self.assertTrue(a[.15]<a[.35]<a[1.])
        self.assertEqual([len(a[f]) for f in [.15,.35,1.]],[15,35,100])

    def test_last_five_exact_end(self):
        vectors=np.eye(8,dtype=np.float32);lookup={str(i):i for i in range(8)}
        h,_=build_history(list(lookup),lookup,vectors,history_k=5)
        np.testing.assert_array_equal(np.flatnonzero(h),np.arange(3,8))

    def test_objective_matches_double_reference(self):
        from scipy.special import expit
        rng=np.random.default_rng(2);x=rng.normal(size=(70,9)).astype(np.float32);y=rng.integers(0,2,70)
        t=rng.normal(size=10);lam=.03
        value,gradient=objective(t,x,y,lam,17)
        logits=x.astype(float)@t[:-1]+t[-1]
        expected=np.mean(np.logaddexp(0,logits)-y*logits)+lam/2*np.sum(t[:-1]**2)
        g=np.r_[x.astype(float).T@(expit(logits)-y)/len(y)+lam*t[:-1],np.mean(expit(logits)-y)]
        self.assertAlmostEqual(value,expected,places=6);np.testing.assert_allclose(gradient,g,atol=1e-7)

    def test_pca_fit_population_and_shared_projection(self):
        x=np.random.default_rng(5).normal(size=(15,6)).astype(np.float32)
        lookup={str(i):i for i in range(15)}
        tr=[{'history':['0','1'],'news_ids':['2','3','4']}]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);v=fit_representation(tr,x,lookup,3,out);p=np.load(out/'pca.npz')
            self.assertEqual(set(p['fit_news_ids']),set(map(str,range(5))))
            np.testing.assert_allclose(p['mean'],x[:5].mean(axis=0,dtype=float))
            expected=(x-p['mean'])@p['components'];expected/=np.linalg.norm(expected,axis=1,keepdims=True)
            np.testing.assert_allclose(v,expected,atol=1e-6)
            p.close()
            x[14]+=1000;v2=fit_representation(tr,x,lookup,3,out)
            np.testing.assert_allclose(v[:5],v2[:5],atol=1e-6)

if __name__=='__main__':unittest.main()
