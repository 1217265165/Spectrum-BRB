"""Synthetic interface tests: no formal diagnostic sample is evaluated."""
import unittest
from unittest.mock import patch
import numpy as np

from spectrum_brb.inference.taxonomy import (Calibration, MODULE_IDS, ROUTES, PARAMETER_NAMES,
                              local_distribution, route_and_rank, decompose_error)


class TestSA16Adapter(unittest.TestCase):
    def setUp(self):
        self.local = {s: dict.fromkeys(ids, 1 / len(ids)) for s, ids in ROUTES.items()}
        self.system = dict(normal=.01, amp_error=.8, freq_error=.01, ref_error=.18)

    def test_scope(self):
        self.assertEqual([len(x) for x in ROUTES.values()], [9, 3, 4])
        self.assertEqual(len(set(m for ids in ROUTES.values() for m in ids)), 16)
        self.assertEqual(len(PARAMETER_NAMES), 19)

    def test_parameter_contract(self):
        for values in ([1.] * 18, [1.] * 20, [float('nan')] * 19, [6.] * 19):
            with self.assertRaises(ValueError):
                Calibration(tuple(values))

    def test_local_formula_and_scale(self):
        state = 'freq_error'
        evidence = dict(zip(ROUTES[state], [1., 2., 3.]))
        prior = dict(zip(ROUTES[state], [.2, .3, .5]))
        c = Calibration(tuple([1.] * 19))
        trace = local_distribution(state, evidence, prior, c)
        expected = np.array([.2, .6, 1.5]); expected /= expected.sum()
        np.testing.assert_allclose(list(trace['local_probability'].values()), expected)
        v = list(c.values); v[3] = 2
        changed = local_distribution(state, evidence, prior, Calibration(tuple(v)))
        self.assertGreater(changed['local_probability']['SA16_04'], trace['local_probability']['SA16_04'])

    def test_missing_evidence_is_error(self):
        with self.assertRaises(ValueError):
            local_distribution('freq_error', {}, self.local['freq_error'], Calibration.initial())

    def test_secondary_floor_and_rank_adjustment(self):
        # Three primary modules dominate; secondary champion is explicitly lifted.
        ids = ROUTES['amp_error']
        self.local['amp_error'] = dict(zip(ids, [.3, .3, .3] + [.1/6] * 6))
        trace = route_and_rank(self.system, self.local)
        self.assertEqual(trace['effective_weights']['ref_error'], .25)
        self.assertIsNotNone(trace['adjusted_module'])
        self.assertIn(trace['adjusted_module'], trace['ranking'][:3])
        self.assertGreater(sum(trace['after_adjustment'].values()), 1)
        self.assertAlmostEqual(sum(trace['metric_only_normalized'].values()), 1)
        rank = sorted(trace['candidate_ids'], key=lambda m: (-trace['metric_only_normalized'][m], MODULE_IDS.index(m)))
        self.assertEqual(rank, trace['ranking'])

    def test_no_top10_truncation(self):
        trace = route_and_rank(self.system, self.local, mode='all')
        self.assertEqual(len(trace['ranking']), 16)
        self.assertEqual(list(trace['after_adjustment']), list(MODULE_IDS))

    def test_boundary_is_strict(self):
        system = dict(normal=.01, amp_error=.96, freq_error=.01, ref_error=.02)
        self.assertEqual(len(route_and_rank(system, self.local)['active_routes']), 1)

    def test_no_hypothesis_and_nonfinite(self):
        t = route_and_rank(dict(normal=1., amp_error=0., freq_error=0., ref_error=0.), {})
        self.assertEqual(t['status'], 'NO_ACTIVE_HYPOTHESIS')
        bad = self.system.copy(); bad['normal'] = float('nan')
        with self.assertRaises(ValueError):
            route_and_rank(bad, self.local)

    def test_error_decomposition(self):
        trace = route_and_rank(self.system, self.local, mode='hard')
        self.assertTrue(decompose_error('SA16_01', trace)['route_excluded'])
        a = decompose_error('SA16_16', trace)
        self.assertTrue(a['within_candidate_top1_error'])
        self.assertFalse(a['route_excluded'])

    def test_original_policy_equivalence(self):
        import legacy_gate_reference as module_brb
        rng = np.random.RandomState(9182)
        for _ in range(100):
            local = {s: dict(zip(ids, rng.dirichlet(np.ones(len(ids)))))
                     for s, ids in ROUTES.items()}
            p = rng.dirichlet(np.ones(4))
            system = dict(zip(('normal', 'amp_error', 'freq_error', 'ref_error'), p))
            new = route_and_rank(system, local)
            if new['status'] != 'OK':
                continue
            # Only the local distribution is substituted; execute original gate.
            with patch.object(module_brb, 'hierarchical_module_infer',
                              side_effect=lambda state, features, prior: local[state]):
                old = module_brb.hierarchical_module_infer_soft_gating(system, {})
            self.assertEqual(new['ranking'][:10], [r['name'] for r in old['fused_topk']])
            for row in old['fused_topk']:
                self.assertAlmostEqual(new['after_adjustment'][row['name']], row['prob'])


if __name__ == '__main__':
    unittest.main()
