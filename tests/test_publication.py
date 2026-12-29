import unittest
from scripts.maintenance.publication_policy import private_thesis_path


class PublicationTest(unittest.TestCase):
    def test_thesis_and_embedded_templates_are_private(self):
        for path in ['draft.DOCX','outputs/thesis/current/final.pdf',
                     'results/chapter4/chapter4_revised.html','results/chapter4/appendix.md',
                     'archive/layout_20261229/frozen/results/chapter4/chapter4_revised.md',
                     'scripts/prepare_gap_thesis.py','scripts/thesis/render_word.ps1',
                     'archive/layout_20261229/frozen/scripts/prepare_response_figure.py']:
            self.assertTrue(private_thesis_path(path),path)

    def test_research_assets_remain_public(self):
        for path in ['src/spectrum_brb/inference/pooling.py','docs/chapter2.md',
                     'outputs/chapters/chapter4/figures/search.pdf',
                     'outputs/validation/support_gap/report.html',
                     'scripts/maintenance/build_result_index.py','docs/source_manifest.json']:
            self.assertFalse(private_thesis_path(path),path)


if __name__=='__main__':unittest.main()
