"""Math and policy regressions independent of any reserved dataset."""
import unittest
import numpy as np

from spectrum_brb.inference.taxonomy import ROUTES, MODULE_IDS, route_and_rank
from spectrum_brb.inference.routing import temperature_distribution, rank_routes, calibrate_temperatures


def locals():
    return {s:{m:(i+1)/sum(range(1,len(ids)+1)) for i,m in enumerate(ids)} for s,ids in ROUTES.items()}


class RouteRevisionTests(unittest.TestCase):
    def test_identity(self):
        for s,p in locals().items():self.assertEqual(p,temperature_distribution(p,s,1.))

    def test_independent_power(self):
        for s,p in locals().items():
            q=temperature_distribution(p,s,.25);a=np.array(list(p.values()))**4;a/=a.sum()
            np.testing.assert_allclose(list(q.values()),a,atol=1e-15)

    def test_order_and_ties(self):
        for s,ids in ROUTES.items():
            p=dict.fromkeys(ids,1/len(ids));q=temperature_distribution(p,s,.25)
            self.assertEqual(len(set(q.values())),1)
        p=locals()['ref_error'];p['SA16_01']=p['SA16_08']=(p['SA16_01']+p['SA16_08'])/2
        q=temperature_distribution(p,'ref_error',.25);self.assertEqual(q['SA16_01'],q['SA16_08'])

    def test_invalid(self):
        for t in [0,-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):temperature_distribution(locals()['ref_error'],'ref_error',t)
        with self.assertRaises(ValueError):temperature_distribution({'SA16_01':1.},'ref_error',1.)

    def test_zero_stays_zero(self):
        p=dict.fromkeys(ROUTES['ref_error'],0.);p['SA16_09']=1.
        self.assertEqual(p,temperature_distribution(p,'ref_error',.25))

    def test_legacy_exact(self):
        p={'normal':.01,'amp_error':.8,'freq_error':.1,'ref_error':.09}
        a=route_and_rank(p,locals(),'soft');b=rank_routes(p,locals(),secondary_lift=True)
        for k in a:self.assertEqual(a[k],b[k])

    def test_no_lift_only_changes_post_mixture(self):
        p={'normal':.01,'amp_error':.94,'freq_error':.03,'ref_error':.02};local=locals()
        local['amp_error']={m:(.33 if i<3 else .01/6) for i,m in enumerate(ROUTES['amp_error'])}
        a=rank_routes(p,local,secondary_lift=True);b=rank_routes(p,local,secondary_lift=False)
        self.assertEqual(a['active_routes'],b['active_routes']);self.assertEqual(a['effective_weights'],b['effective_weights'])
        self.assertEqual(a['before_adjustment'],b['before_adjustment']);self.assertEqual(b['after_adjustment'],b['before_adjustment'])
        self.assertIsNone(b['adjusted_module'])

    def test_no_activation(self):
        p={'normal':1.,'amp_error':0.,'freq_error':0.,'ref_error':0.}
        for lift in [True,False]:
            tr=rank_routes(p,locals(),secondary_lift=lift)
            self.assertEqual(tr['status'],'NO_ACTIVE_HYPOTHESIS');self.assertEqual(tr['ranking'],[])

    def test_hard_ranking_unchanged(self):
        p={'normal':.01,'amp_error':.8,'freq_error':.1,'ref_error':.09}
        a=rank_routes(p,locals(),mode='hard');b=rank_routes(p,locals(),dict.fromkeys(ROUTES,.25),False,'hard')
        self.assertEqual(a['ranking'],b['ranking'])

    def test_training_only_and_deterministic_fit(self):
        rows=[]
        for s,ids in ROUTES.items():
            for m in ids:rows.append({'state':s,'truth':m,'split':'train','probabilities':dict.fromkeys(ids,1/len(ids))})
        ts,trials=calibrate_temperatures(rows)
        self.assertEqual(len(trials),15)
        # Uniform distributions have identical likelihood; prefer identity on exact ties.
        self.assertTrue(all(t in [.25,.5,1.,2.,4.] for t in ts.values()))
        rows[0]['split']='validation'
        with self.assertRaises(ValueError):calibrate_temperatures(rows)


if __name__=='__main__':unittest.main()
