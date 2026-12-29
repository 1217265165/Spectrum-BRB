import unittest
import numpy as np
from spectrum_brb.inference.gap_reliability import reliability_logs, reliability_arrays
from spectrum_brb.inference.support_gaps import corrected_logs
from spectrum_brb.inference.pooling import GROUPS
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES
from spectrum_brb.optimization.gap_reliability import project, predict, evaluate


class GapReliabilityTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.logs = -rng.random((16, 16, 9))
        self.penalty = rng.random((16, 16, 9))*2
        self.unstable = self.penalty*.25
        self.eta = [.2, .1, .3]

    def test_zero_reproduces_parent_exactly(self):
        np.testing.assert_array_equal(reliability_logs(self.logs, self.penalty, self.unstable, self.eta, [0]*3),
                                      corrected_logs(self.logs, self.penalty, self.eta))

    def test_reference_formula_and_bounds(self):
        kappa = [.2, .8, 1.]
        actual = reliability_logs(self.logs, self.penalty, self.unstable, self.eta, kappa)
        expected = self.logs.copy()
        for g, ids in enumerate(GROUPS):
            for n in range(16):
                for m in ids:
                    for f in range(9):
                        expected[n, m, f] -= self.eta[g]*(1-kappa[g]*.25)*self.penalty[n, m, f]
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)
        self.assertTrue(np.all(actual <= self.logs))
        self.assertTrue(np.all(actual >= corrected_logs(self.logs, self.penalty, self.eta)))

    def test_stable_gaps_unchanged(self):
        np.testing.assert_array_equal(reliability_logs(self.logs, self.penalty, self.unstable*0, self.eta, [1]*3),
                                      corrected_logs(self.logs, self.penalty, self.eta))

    def test_projection_and_validation(self):
        np.testing.assert_array_equal(project([-1, .3, 5]), [0, .3, 1])
        np.testing.assert_array_equal(project(project([-1, .3, 5])), [0, .3, 1])
        for z in ([1, 2], [1, 2, np.nan]):
            with self.assertRaises(ValueError): project(z)
        with self.assertRaises(ValueError):
            reliability_logs(self.logs, self.penalty, self.penalty*2, self.eta, [0]*3)

    def test_scalar_gap_weights_endpoints_and_binding(self):
        model = dict(profiles={m:dict(references={'x':dict(low=0.,high=3.,width=1.)}) for m in MODULE_IDS})
        refs = dict(profiles={m:{'x':dict(scale=.1,gaps=[[1.,2.]],persistence=[.75])} for m in MODULE_IDS})
        values = [0.,1.,1.25,1.5,1.75,2.,3.]
        logs,mask,penalty,unstable = reliability_arrays([{'x':v} for v in values],model,refs)
        np.testing.assert_allclose(unstable,penalty*.25,atol=1e-14,rtol=0)
        adjusted = reliability_logs(logs,penalty,unstable,[.2]*3,[1]*3)
        for i,v in enumerate(values):
            expected = -.2*.75*.5*(min(v-1,2-v)/.1)**2 if 1 < v < 2 else 0.
            np.testing.assert_allclose(adjusted[i,:,0],expected,atol=1e-14,rtol=0)
        np.testing.assert_array_equal(adjusted[:,0],adjusted[:,7])

    def test_no_output_and_two_path_support(self):
        cache = dict(logs=self.logs,penalty=self.penalty,unstable=self.unstable,mask=np.ones((16,9),bool),
            weights=np.tile([.6,.4,0.],(16,1)),fold=np.zeros(16,int),temperatures={0:dict.fromkeys(ROUTES,1.)})
        cache['weights'][0] = 0
        source = dict(eta=self.eta,rho=[0.,.2,.3]);theta = np.r_[np.ones(16),[1.5]*3]
        p0,_ = predict(cache,[0]*3,source,theta);p,_ = predict(cache,[1]*3,source,theta)
        np.testing.assert_array_equal(p[0],np.zeros(16))
        np.testing.assert_array_equal(p>0,p0>0)
        np.testing.assert_allclose(p[1:].sum(axis=1),1.,atol=1e-14,rtol=0)

    def test_local_order_can_change_and_support_cannot(self):
        logs = np.zeros((16, 16, 1)); penalty = np.zeros_like(logs); unstable = np.zeros_like(logs)
        ids = GROUPS[0]; a, b = ids[:2]
        penalty[:, a, 0] = 2.; penalty[:, b, 0] = 1.8; unstable[:, a, 0] = .5
        cache = dict(logs=logs, mask=np.ones((16, 1), bool), penalty=penalty, unstable=unstable,
                     weights=np.tile([1., 0., 0.], (16, 1)), fold=np.zeros(16, int),
                     temperatures={0:dict.fromkeys(ROUTES, 1.)}, truth=np.arange(16))
        theta = np.r_[np.ones(16), [1.5]*3]
        source = dict(eta=[.2]*3, rho=[0]*3, weighted_pool=0., weighted_gap=.00004,
                      Top1_hits=0, Top3_hits=0)
        p0, l0 = predict(cache, [0]*3, source, theta); p, local = predict(cache, [1]*3, source, theta)
        self.assertLess(l0[0, a], l0[0, b]); self.assertGreater(local[0, a], local[0, b])
        np.testing.assert_array_equal(p > 0, p0 > 0)
        cfg = dict(x0=theta, coefficients={'Full':dict(rank_mu=.1, alpha_lambda=.05, gamma_lambda=.001, margin=.1)})
        result = evaluate(cache, [.3, 0., 0.], cfg, source)
        self.assertAlmostEqual(result['R_kappa'], .03)
        self.assertAlmostEqual(result['objective']-result['original_objective'], .00007)


if __name__ == '__main__': unittest.main()
