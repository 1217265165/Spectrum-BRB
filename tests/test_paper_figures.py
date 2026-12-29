from pathlib import Path
import unittest
import numpy as np
from spectrum_brb.visualization.paper_revision import response_series, training_series, localization_series

ROOT = Path(__file__).resolve().parents[1]


class PaperFigureTests(unittest.TestCase):
    def test_localization_uses_frozen_choices_and_all_rankings(self):
        data, sources = localization_series(ROOT)
        self.assertEqual(data.seed.tolist(), [0, 20261104, 20261103])
        self.assertEqual(data.n.tolist(), [240, 240, 240])
        self.assertEqual(data.Top1_hits.tolist(), [155, 154, 153])
        self.assertEqual(data.Top3_hits.tolist(), [200, 206, 204])
        self.assertEqual(len(sources), 10)
        self.assertGreater(data.Top3_percent.iloc[1], data.Top3_percent.iloc[0])
        self.assertLess(data.Top1_percent.iloc[1], data.Top1_percent.iloc[0])

    def test_all_responses_retained(self):
        data, _ = response_series(ROOT)
        self.assertEqual(data.shape, (816,17))
        np.testing.assert_allclose(data.frequency_ghz.iloc[[0,-1]], [.03,8.18])


    def test_every_generation_and_selected_history(self):
        seeds, summary, initial, sources = training_series(ROOT)
        self.assertEqual((len(seeds),len(summary),len(sources)), (480,160,6))
        self.assertEqual(seeds.candidate_count.sum(), 5760)
        for _, values in seeds.groupby(['group','seed']):
            np.testing.assert_array_equal(values.generation, np.arange(1,81))
            self.assertTrue(np.all(np.diff(values.selected_objective) <= 0))
            self.assertLessEqual(values.selected_objective.max(), initial)
