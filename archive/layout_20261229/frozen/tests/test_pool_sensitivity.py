import unittest
import numpy as np
from spectrum_brb.optimization.pool_parameters import decode, initial_coordinates, comparison_key, advancement
from spectrum_brb.optimization.parameters import batch_predict
from spectrum_brb.inference.pooling import aggregate


class TestPoolSensitivity(unittest.TestCase):
    def setUp(self):
        self.center = np.r_[np.ones(16), [1.5]*3]

    def test_initial(self):
        x, rho, z = decode(initial_coordinates(self.center), self.center)
        np.testing.assert_array_equal(x, self.center)
        np.testing.assert_array_equal(rho, np.zeros(3))
        np.testing.assert_array_equal(z, initial_coordinates(self.center))

    def test_projection_and_frozen_priors(self):
        z = [-4, .3, 8, -1, 2, 9]
        x, rho, projected = decode(z, self.center)
        np.testing.assert_array_equal(projected, [0, .3, 1, .1, 2, 5])
        np.testing.assert_array_equal(x[:16], self.center[:16])
        np.testing.assert_array_equal(decode(projected, self.center)[2], projected)
        self.assertEqual(x[0], x[7])
        np.testing.assert_array_equal(self.center, np.r_[np.ones(16), [1.5]*3])

    def test_invalid(self):
        for z in [[0]*5, [0, 0, 0, 1, 1, np.nan]]:
            with self.assertRaises(ValueError):
                decode(z, self.center)

    def test_comparator(self):
        def r(i, j, feasible=True, deficit=0):
            return dict(evaluation=i, objective=j, feasible=feasible, normalized_deficit=deficit)
        self.assertLess(comparison_key(r(0, .4)), comparison_key(r(1, .4)))
        self.assertLess(comparison_key(r(1, .3)), comparison_key(r(0, .4)))
        self.assertLess(comparison_key(r(0, .4)), comparison_key(r(1, .1, False, .01)))

    def test_gate_does_not_reselect(self):
        base = dict(Top1_hits=100, Top3_hits=130)
        runs = [dict(seed=1, Top1_hits=99, Top3_hits=135),
                dict(seed=2, Top1_hits=110, Top3_hits=140),
                dict(seed=3, Top1_hits=100, Top3_hits=131)]
        self.assertFalse(advancement(base, runs, 1)['passed'])
        self.assertTrue(advancement(base, runs, 2)['passed'])
        for r in runs:
            r.update(Top1_hits=100, Top3_hits=130)
        self.assertFalse(advancement(base, runs, 2)['passed'])

    def test_injection_single_double_none(self):
        from spectrum_brb.inference.taxonomy import ROUTES
        a = -np.random.default_rng(812).uniform(0, 4, (3, 16, 4))
        mask = np.ones((16, 4), bool)
        w = np.array([[1, 0, 0], [.6, .4, 0], [0, 0, 0]])
        temp = dict.fromkeys(ROUTES, 1.)
        x, rho, _ = decode([.2, .3, .4, 2, 2, 2], self.center)
        b, _, _ = batch_predict(aggregate(a, mask, [0]*3), w, self.center, temp)
        p, _, _ = batch_predict(aggregate(a, mask, rho), w, x, temp)
        np.testing.assert_array_equal(p > 0, b > 0)
        np.testing.assert_array_equal(p[-1], np.zeros(16))
        np.testing.assert_allclose(p.sum(1), [1, 1, 0], atol=1e-15)
        self.assertGreater(np.max(np.abs(p-b)), 1e-4)


if __name__ == '__main__':
    unittest.main()
