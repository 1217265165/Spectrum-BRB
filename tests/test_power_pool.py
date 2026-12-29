import unittest
import numpy as np
from spectrum_brb.inference.pooling import aggregate, log_memberships, GROUPS
from spectrum_brb.inference.taxonomy import MODULE_IDS
from spectrum_brb.inference.reference import compatibility_score


class TestPowerPool(unittest.TestCase):
    def setUp(self):
        self.a = -np.random.default_rng(28).uniform(0, 4, (25, 16, 7))
        self.mask = np.ones((16, 7), dtype=bool)

    def test_arithmetic_endpoint(self):
        np.testing.assert_allclose(aggregate(self.a, self.mask, [0]*3),
                                   1+3*np.exp(self.a).mean(axis=2), rtol=0, atol=1e-15)

    def test_geometric_endpoint(self):
        np.testing.assert_allclose(aggregate(self.a, self.mask, [1]*3),
                                   1+3*np.exp(self.a.mean(axis=2)), atol=1e-15)

    def test_monotonicity_and_bounds(self):
        before = aggregate(self.a, self.mask, [0]*3)
        for rho in [.1, .3, .8, 1-1e-12, 1.]:
            current = aggregate(self.a, self.mask, [rho]*3)
            self.assertTrue(np.all(current <= before+1e-12))
            self.assertTrue(np.all((current >= 1) & (current <= 4)))
            before = current

    def test_padding_and_tied_support(self):
        self.mask[:, -2:] = False
        self.a[:, 7] = self.a[:, 0]
        x = aggregate(self.a, self.mask, [.2, .3, .4])
        self.a[:, :, -2:] = -800
        np.testing.assert_array_equal(x, aggregate(self.a, self.mask, [.2, .3, .4]))
        np.testing.assert_array_equal(x[:, 0], x[:, 7])

    def test_extremes(self):
        self.a[:] = -800
        for v in [0, .5, 1-1e-12, 1]:
            np.testing.assert_array_equal(aggregate(self.a, self.mask, [v]*3), np.ones((25, 16)))
        self.a[:] = 0
        np.testing.assert_array_equal(aggregate(self.a, self.mask, [.3]*3), np.full((25, 16), 4.))

    def test_original_formula(self):
        model = {'profiles': {m: {'references': {'a': {'low': 1., 'high': 2., 'width': .7},
                'b': {'low': -1., 'high': 0., 'width': .3}}} for m in MODULE_IDS}}
        obs = [{'a': 3., 'b': -.5}, {'a': -4., 'b': 10.}]
        logs, mask = log_memberships(obs, model)
        expected = [[compatibility_score(o, model)[m] for m in MODULE_IDS] for o in obs]
        np.testing.assert_allclose(aggregate(logs, mask, [0]*3), expected, atol=1e-15)

    def test_scalar_reference(self):
        rho = [.23, .59, .89]
        p = aggregate(self.a, self.mask, rho)
        for g, ids in enumerate(GROUPS):
            for j in ids:
                expected = 1+3*np.mean(np.exp(self.a[:, j])**(1-rho[g]), axis=1)**(1/(1-rho[g]))
                np.testing.assert_allclose(p[:, j], expected, atol=2e-14)

    def test_invalid(self):
        for r in [[0, 0], [-.1, 0, 0], [0, 1.1, 0], [0, np.nan, 0]]:
            with self.assertRaises(ValueError):
                aggregate(self.a, self.mask, r)


if __name__ == '__main__':
    unittest.main()
