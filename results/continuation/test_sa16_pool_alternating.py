import unittest
import numpy as np
from tools.run_sa16_pool_alternating import graft
from BRB.sa16_pool_sensitivity import comparison_key, decode


class AlternatingTests(unittest.TestCase):
    def test_pool_changes_only_pool(self):
        context = np.array([.1,.2,.3,1.5,1.6,1.7])
        z = graft('pool', context, [.4,.5,.6])
        np.testing.assert_array_equal(z, [.4,.5,.6,1.5,1.6,1.7])
        np.testing.assert_array_equal(context, [.1,.2,.3,1.5,1.6,1.7])

    def test_gamma_changes_only_gamma(self):
        np.testing.assert_array_equal(graft('gamma', [.1,.2,.3,1.5,1.6,1.7], [1,2,3]), [.1,.2,.3,1,2,3])

    def test_projection_and_binding(self):
        center = np.r_[np.ones(16), [1.5]*3]
        theta, rho, z = decode([-1,2,.5,0,9,1.5], center)
        np.testing.assert_array_equal(rho, [0,1,.5])
        np.testing.assert_array_equal(theta[:16], 1)
        np.testing.assert_array_equal(z, [0,1,.5,.1,5,1.5])

    def test_comparison_unchanged(self):
        anchor = dict(feasible=True, normalized_deficit=0, objective=.4, evaluation=1)
        bad = dict(feasible=False, normalized_deficit=1/480, objective=.1, evaluation=2)
        tie = dict(anchor, evaluation=3)
        self.assertLess(comparison_key(anchor), comparison_key(bad))
        self.assertLess(comparison_key(anchor), comparison_key(tie))


if __name__ == '__main__': unittest.main()
