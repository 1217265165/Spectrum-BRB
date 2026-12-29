import unittest
import numpy as np
from spectrum_brb.inference.support_gaps import select_gaps, corrected_logs, gap_penalties
from spectrum_brb.inference.taxonomy import MODULE_IDS


class SupportGapsTest(unittest.TestCase):
    def test_clusters_and_threshold(self):
        v = np.r_[np.arange(6)*.01, 1+np.arange(6)*.01, 2+np.arange(6)*.01]
        self.assertEqual(select_gaps(v, 0, 3, .1), [[.05,1.], [1.05,2.]])
        self.assertEqual(select_gaps(v, 0, 3, 1.), [])

    def test_no_small_cluster_or_outside_interval(self):
        v = np.r_[0., np.arange(10)+20.]
        self.assertEqual(select_gaps(v, 0, 30, 1.), [])
        self.assertEqual(select_gaps(np.r_[np.zeros(6), np.ones(6)], .1, .9, .01), [])

    def test_zero_regression_and_validity(self):
        a = -np.arange(32).reshape(2,16,1).astype(float)
        b = np.ones_like(a)
        np.testing.assert_array_equal(corrected_logs(a,b,[0,0,0]),a)
        np.testing.assert_array_equal(corrected_logs(a,b,[1,1,1]),a-1)
        for invalid in ([0,-1,0], [0,0,np.nan], [0,0,2], [0,0]):
            with self.assertRaises(ValueError): corrected_logs(a,b,invalid)

    def test_gap_endpoints_and_independent_scalar_formula(self):
        model=dict(profiles={m:dict(references={'x':dict(low=0.,high=3.,width=1.)}) for m in MODULE_IDS})
        gaps=dict(profiles={m:{'x':dict(scale=.1,gaps=[[1.,2.]])} for m in MODULE_IDS})
        x=[-.5,0.,1.,1.25,1.5,1.75,2.,3.,3.5]
        logs,mask,penalty=gap_penalties([{'x':v} for v in x],model,gaps)
        for i,v in enumerate(x):
            expected=.5*(min(v-1,2-v)/.1)**2 if 1<v<2 else 0.
            np.testing.assert_allclose(penalty[i,:,0],expected,atol=1e-12,rtol=0)
        np.testing.assert_allclose(corrected_logs(logs,penalty,[.5]*3),logs-.5*penalty,atol=1e-12,rtol=0)


if __name__ == '__main__':
    unittest.main()
