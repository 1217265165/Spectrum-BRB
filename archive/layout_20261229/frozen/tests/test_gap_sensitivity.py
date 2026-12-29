import unittest
import numpy as np
from spectrum_brb.optimization.gap_sensitivity import decode, predict, evaluate


class GapSensitivityTest(unittest.TestCase):
    def setUp(self):
        self.center = np.r_[np.ones(16), [1.5]*3]

    def test_projection_preserves_prior_and_binding(self):
        theta = decode([-2, 2., 7], self.center)
        np.testing.assert_array_equal(theta[:16], self.center[:16])
        np.testing.assert_array_equal(theta[16:], [.1, 2., 5.])
        np.testing.assert_array_equal(decode(theta[16:], self.center), theta)
        for z in ([1, 2], [1, 2, np.nan]):
            with self.assertRaises(ValueError): decode(z, self.center)

    def test_unchanged_within_route_order_and_active_support(self):
        from spectrum_brb.inference.taxonomy import ROUTES
        from spectrum_brb.optimization.parameters import GROUPS
        rng = np.random.default_rng(41)
        evidence = 1+3*rng.random((32, 16))
        evidence[:, 7] = evidence[:, 0]
        weights = rng.random((32, 3)); weights[::2, 0] = 0.
        weights /= weights.sum(axis=1, keepdims=True)
        cache = dict(evidence=evidence, weights=weights, fold=np.zeros(32, int),
                     temperatures={0:dict.fromkeys(ROUTES, 1.)})
        p0, local0 = predict(cache, self.center)
        p, local = predict(cache, decode([.2, 3., 4.], self.center))
        np.testing.assert_array_equal(p > 0, p0 > 0)
        for ids in GROUPS:
            np.testing.assert_array_equal(np.argsort(-local[:, ids], axis=1, kind='stable'),
                                          np.argsort(-local0[:, ids], axis=1, kind='stable'))
        self.assertGreater(np.max(np.abs(p-p0)), .01)

    def test_regularizer_uses_original_center(self):
        from spectrum_brb.inference.taxonomy import ROUTES
        cache = dict(evidence=np.ones((16, 16)), weights=np.tile([1/3]*3, (16, 1)),
                     fold=np.zeros(16, int), temperatures={0:dict.fromkeys(ROUTES, 1.)},
                     truth=np.arange(16))
        cfg = dict(x0=self.center, coefficients={'Full':dict(rank_mu=.1, alpha_lambda=.05,
                                                            gamma_lambda=.001, margin=.1)})
        r = evaluate(cache, [2., 1.5, 1.5], cfg, [0, 0], .0003)
        self.assertAlmostEqual(r['R_gamma'], .25)
        self.assertAlmostEqual(r['weighted_gamma'], .00025)
        self.assertAlmostEqual(r['objective']-r['original_objective'], .0003)


if __name__ == '__main__': unittest.main()
