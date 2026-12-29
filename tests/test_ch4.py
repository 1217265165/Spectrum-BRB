import unittest
import numpy as np
from spectrum_brb.optimization.parameters import pack, expand, project, validate, batch_predict, objective, confidence, rankings


class Chapter4Tests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([1.]*16+[1.5]*3)

    def test_coordinates(self):
        np.testing.assert_array_equal(expand(pack(self.x)), self.x)
        z = pack(self.x); z[0] = 2
        self.assertEqual(expand(z)[7], 2)

    def test_projection_and_no_projection(self):
        z = pack(self.x); z[0] = 6
        self.assertEqual(project(z)[0], 5)
        self.assertEqual(validate(expand(z))[0], 6)
        z[1] = -1
        with self.assertRaises(ValueError): validate(expand(z))

    def test_invalid(self):
        for value in [0, -1, np.nan, np.inf]:
            x = self.x.copy(); x[4] = value
            with self.assertRaises(ValueError): validate(x)
        x = self.x.copy(); x[7] = 2
        with self.assertRaises(ValueError): validate(x)

    def test_objective_closed_form(self):
        p = np.eye(16)*.7+(1-np.eye(16))*.02
        r = objective(p, np.arange(16), self.x, self.x)
        self.assertAlmostEqual(r['objective'], 0)
        z = np.zeros((16, 16))
        r = objective(z, np.arange(16), self.x, self.x)
        self.assertAlmostEqual(r['objective'], 1.01)
        x = self.x.copy(); x[0] = x[7] = 2; x[16] = 2.5
        r = objective(p, np.arange(16), x, self.x)
        self.assertAlmostEqual(r['objective'], .101)

    def test_confidence(self):
        q = np.ones((1, 16))/16
        np.testing.assert_allclose(confidence(q, [16]), [[1, 0, 3/16]])
        self.assertTrue(np.isnan(confidence(q*0, [0])).all())

    def test_tie_and_no_output(self):
        self.assertEqual(rankings(np.ones((1,16)))[0].tolist(), list(range(16)))
        self.assertTrue((rankings(np.zeros((1,16))) == -1).all())

    def test_batch_basic(self):
        p, l, q = batch_predict(np.ones((16,16)), np.tile([.75,0,.25], (16,1)), self.x,
                                dict(amp_error=.25,freq_error=.25,ref_error=.25))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_allclose(p[:,0], p[:,7])


if __name__ == '__main__': unittest.main()
