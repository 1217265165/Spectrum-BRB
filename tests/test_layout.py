import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from spectrum_brb.layout import artifact_path, verify_archived_hash, default_output, repository_root, OUTPUT_CATEGORIES
from spectrum_brb.io import write_json, digest
from spectrum_brb.cli import main


class LayoutTest(unittest.TestCase):
    def test_old_paths_resolve_to_current_artifacts(self):
        root=repository_root()
        for old,new in [('results/chapter2/data','outputs/simulation/reference'),
                        ('results/chapter3','outputs/chapters/chapter3'),
                        ('results/support_gap_study_20261229','outputs/validation/support_gap')]:
            self.assertEqual(artifact_path(root,old),root/new)
            self.assertTrue(artifact_path(root,old).exists())

    def test_defaults_stay_in_five_categories_and_are_unique(self):
        root=repository_root()
        for command in ['infer','optimize','verify','plot','paper-figures','simulate','compare','chapter2','chapter3','supplement']:
            p=default_output(root,command,'plot','all')
            self.assertIn(p.relative_to(root/'outputs').parts[0],OUTPUT_CATEGORIES)
            self.assertNotEqual(p,default_output(root,command,'plot','all'))
            self.assertFalse(p.exists())

    def test_snapshot_is_explicit_and_mismatches_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frozen=root/'archive/layout_20261229/original.py'
            frozen.parent.mkdir(parents=True);frozen.write_bytes(b'original\n')
            sha=digest(frozen)
            write_json(root/'archive/layout_20261229/frozen_manifest.json',[
                dict(logical_path='scripts/old.py',file=frozen.relative_to(root).as_posix(),sha256=sha)])
            row=verify_archived_hash(root,'scripts/old.py',sha)
            self.assertEqual(row['source'],'frozen_pre_layout_text')
            with self.assertRaises(ValueError):verify_archived_hash(root,'scripts/old.py','0'*64)
            with self.assertRaises(ValueError):artifact_path(root,'../../outside')

    def test_paths_command_does_not_start_work(self):
        stream=io.StringIO()
        with redirect_stdout(stream):main(['paths'])
        for category in OUTPUT_CATEGORIES:self.assertIn(category,stream.getvalue())

    def test_single_figure_defaults_to_its_chapter(self):
        root=repository_root()
        self.assertIn('chapter2',default_output(root,'paper-figures',figure='2-11').parts)
        self.assertIn('chapter4',default_output(root,'paper-figures',figure='4-6').parts)
        self.assertIn('combined_runs',default_output(root,'paper-figures',figure='all').parts)

    def test_presentation_copy_never_overwrites_different_content(self):
        from scripts.maintenance.build_result_index import copy_checked
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'source').write_bytes(b'original')
            row=copy_checked(root,'source','new/copy')
            self.assertEqual(row['sha256'],digest(root/'source'))
            copy_checked(root,'source','new/copy')
            (root/'new/copy').write_bytes(b'user changes')
            with self.assertRaises(FileExistsError):copy_checked(root,'source','new/copy')


if __name__=='__main__':unittest.main()
