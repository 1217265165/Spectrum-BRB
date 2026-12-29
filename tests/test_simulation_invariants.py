"""Scientific invariants of the existing generator, not new fault rules."""
import unittest
import numpy as np
from spectrum_brb.simulation import kernels


class SimulationInvariantTests(unittest.TestCase):
    def setUp(self):
        f = np.linspace(1e7, 8.2e9, 820)
        r = -50 + np.sin(f/1e9)
        self.context = kernels.context(dict(frequency=f, rrs=r, upper=r+.1, lower=r-.1))

    def test_six_frozen_kernels_produce_constant_offsets(self):
        for name in ['attenuator', 'cal_source', 'lo_conversion', 'rbw', 'digital_gain', 'detector']:
            with self.subTest(kernel=name):
                y, _ = getattr(kernels, name)(self.context, {'value': .1})
                self.assertLess(np.ptp(y-self.context['r']), 1e-10)

    def test_attenuator_calibrator_share_observation_at_equal_value(self):
        for value in [.045, .1, .22]:
            a, _ = kernels.attenuator(self.context, {'value': value})
            b, _ = kernels.cal_source(self.context, {'value': value})
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

    def test_amplitude_does_not_cancel_from_all_kernels(self):
        y, _ = kernels.first_mixer(self.context, {'value': .1})
        self.assertGreater(np.ptp(y-self.context['r']), 1e-3)
