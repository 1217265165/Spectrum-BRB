import tempfile
import unittest
from pathlib import Path
import pandas as pd
from spectrum_brb.evaluation.chapters import ranked, paired, verify_chapter2, verify_chapter3
from spectrum_brb.visualization.chapters import render_chapter

ROOT=Path(__file__).resolve().parents[1]


class ChapterTests(unittest.TestCase):
    def test_complete_chapter2_archive(self):
        with tempfile.TemporaryDirectory() as d:
            report=verify_chapter2(ROOT,Path(d))
            self.assertEqual(report['samples'],600)
            self.assertEqual(report['metric_frequency_points'],820)
            self.assertFalse(report['raw_curves_recomputed'])

    def test_complete_chapter3_archive(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);report=verify_chapter3(ROOT,out)
            self.assertEqual(report['module_methods'],6)
            r=pd.read_csv(out/'matched_routing.csv').set_index('method')
            self.assertEqual(r.loc['AllCalibrated','Top3_hits'],134)
            self.assertEqual(r.loc['CalibratedNoLift','Top3_hits'],200)
            p=pd.read_csv(out/'routing_pairs.csv')
            row=p[(p.comparison=='CalibratedNoLift vs HardCalibrated')&(p.metric=='Top3')].iloc[0]
            self.assertEqual((row.recovered,row.new_error),(13,11))

    def test_pairing_is_by_id_and_not_net_only(self):
        b=ranked(pd.DataFrame([dict(sample_id='a',truth='x',ranking=['x']),dict(sample_id='b',truth='x',ranking=['y'])]))
        p=ranked(pd.DataFrame([dict(sample_id='b',truth='x',ranking=['x']),dict(sample_id='a',truth='x',ranking=['y'])]))
        row=paired(b,p,'test')[0]
        self.assertEqual((row['recovered'],row['new_error'],row['net']),(1,1,0))
        with self.assertRaises(AssertionError):paired(pd.concat([b,b]),pd.concat([p,p]),'duplicates')

    def test_private_healthy_data_required(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new'
            with self.assertRaises(ValueError):render_chapter(ROOT,out,'chapter2','healthy')
            self.assertFalse(out.exists())

    def test_unknown_figure_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'new'
            with self.assertRaises(ValueError):render_chapter(ROOT,out,'chapter3','not_a_figure')
            self.assertFalse(out.exists())
