"""Small mathematical checks of evaluation and leakage-sensitive history selection."""
import unittest
import numpy as np
from shared import build_history, impression_metrics, paired_bootstrap, feature_batch


class SharedTests(unittest.TestCase):
    def test_multi_positive_mrr(self):
        m = impression_metrics([1,0,1], [3,2,1], ['a','b','c'], 'train:1')
        self.assertAlmostEqual(m['mrr'], (1+1/3)/2)
        self.assertAlmostEqual(m['auc'], .5)
        self.assertAlmostEqual(m['ndcg5'], (1+1/2)/(1+1/np.log2(3)))

    def test_auc_against_pair_definition(self):
        rng = np.random.default_rng(10)
        for _ in range(30):
            y = np.r_[1,0,rng.integers(0,2,18)]
            s = rng.integers(0,4,len(y))
            p,n = s[y==1],s[y==0]
            expected = ((p[:,None]>n).mean()+.5*(p[:,None]==n).mean())
            m = impression_metrics(y,s,list(map(str,range(len(y)))),'train:2')
            self.assertAlmostEqual(m['auc'],expected)

    def test_ties_do_not_depend_on_input_order(self):
        a = impression_metrics([1,0,1],[0,0,0],['a','b','c'],'train:1')
        b = impression_metrics([1,1,0],[0,0,0],['c','a','b'],'train:1')
        self.assertEqual(a,b)

    def test_history_truncate_before_missing(self):
        h,info = build_history(['a','b','missing'],{'a':0,'b':1},np.eye(2),history_k=1)
        np.testing.assert_array_equal(h,[0,0])
        self.assertEqual(info['valid_length'],0)
        h,_ = build_history(['a','b'],{'a':0,'b':1},np.eye(2))
        np.testing.assert_allclose(h,np.ones(2)/np.sqrt(2),rtol=1e-6)

    def test_constant_bootstrap_difference(self):
        for users in (None,['u','u','v']):
            r = paired_bootstrap([.2,.4,.8],[.1,.3,.7],users=users,repeats=50)
            self.assertAlmostEqual(r['ci_low'],.1)
            self.assertAlmostEqual(r['ci_high'],.1)

    def test_empty_positive_policy_and_features(self):
        m = impression_metrics([0,0],[0,1],['a','b'],'train:1')
        self.assertTrue(all(np.isnan(v) for v in m.values()))
        e=np.array([[1,2]],dtype=float);h=np.array([[3,4]],dtype=float)
        np.testing.assert_array_equal(feature_batch(e,h),[[1,2,3,8]])


if __name__ == '__main__':
    unittest.main()
