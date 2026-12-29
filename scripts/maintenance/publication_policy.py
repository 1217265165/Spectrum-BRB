"""Publication boundary: research assets may be public, thesis text stays local."""
from pathlib import PurePosixPath


WORD_TOOLS = {
    'extract_docx.ps1', 'inspect_thesis.py', 'render_word.ps1', 'revise_docx.ps1',
    'prepare_gap_thesis.py', 'prepare_reliability_thesis.py',
    'prepare_sensitivity_thesis.py', 'prepare_thesis_revision.py',
    'prepare_figure_revision.py', 'prepare_localization_figure.py',
    'prepare_response_figure.py',
}


def private_thesis_path(value):
    path = PurePosixPath(str(value).replace('\\', '/').lower())
    if path.suffix in {'.doc', '.docx', '.docm', '.odt'}:
        return True
    if path.name in WORD_TOOLS:
        return True
    if 'thesis' in path.parts or '论文' in str(path) or '大论文' in str(path):
        return True
    if path.name.startswith('chapter') and '_revised' in path.stem:
        return True
    if path.parent.name == 'chapter4' and path.suffix in {'.html', '.md'}:
        return path.stem in {'appendix', 'acceptance', 'changes'}
    if path.suffix == '.pdf' and any(term in path.name for term in ('thesis','dissertation')):
        return True
    return False
