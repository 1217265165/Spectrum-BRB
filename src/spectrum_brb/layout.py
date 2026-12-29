"""Canonical output categories and auditable lookup of pre-layout artifacts."""
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from spectrum_brb.io import read_json, digest

OUTPUT_CATEGORIES = ('simulation', 'validation', 'comparisons', 'chapters', 'archive')


def repository_root():
    for parent in Path(__file__).resolve().parents:
        if (parent/'pyproject.toml').is_file() and (parent/'configs').is_dir():
            return parent
    raise FileNotFoundError('Run from a Spectrum-BRB checkout containing configs and pyproject.toml')


@lru_cache(maxsize=8)
def _moves(root):
    path = Path(root)/'docs/layout_plan.json'
    return sorted(read_json(path)['moves'], key=lambda item:len(item[0]), reverse=True) if path.exists() else []


def artifact_path(root, logical_path):
    root = Path(root).resolve()
    relative = str(logical_path).replace('\\', '/')
    for old, new in _moves(str(root)):
        if relative == old or relative.startswith(old+'/'):
            relative = new+relative[len(old):]
            break
    path = (root/relative).resolve()
    if root not in path.parents:
        raise ValueError('Artifact path must stay inside the repository')
    return path


@lru_cache(maxsize=8)
def _frozen(root):
    path = Path(root)/'archive/layout_20261229/frozen_manifest.json'
    return {(r['logical_path'],r['sha256']):r['file'] for r in read_json(path)} if path.exists() else {}


def verify_archived_hash(root, logical_path, expected):
    """Verify data at their new path, or the explicitly retained original text.

    A frozen source copy proves provenance only. Current computations are tested
    separately; no hash is silently replaced and no modified data are accepted.
    """
    path = artifact_path(root, logical_path)
    if path.is_file() and digest(path) == expected:
        return dict(file=str(path), source='current')
    original = _frozen(str(Path(root).resolve())).get((str(logical_path).replace('\\','/'),expected))
    if original:
        saved = Path(root)/original
        if saved.is_file() and digest(saved) == expected:
            return dict(file=str(saved), source='frozen_pre_layout_text')
    raise ValueError('Archived hash mismatch: '+str(logical_path))


def default_output(root, command, action=None, figure=None):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
    root = Path(root)/'outputs'
    if command in ('chapter2','chapter3'):
        return root/'chapters'/command/'runs'/f'{action}_{figure or "all"}_{stamp}'
    if command in ('plot','paper-figures'):
        chapter = 'chapter2' if figure == '2-11' else 'chapter4'
        if command == 'paper-figures' and figure == 'all':
            return root/'chapters'/'combined_runs'/f'{command}_{stamp}'
        return root/'chapters'/chapter/'runs'/f'{command}_{figure or "all"}_{stamp}'
    if command == 'simulate': return root/'simulation'/'runs'/stamp
    if command == 'compare': return root/'comparisons'/'runs'/stamp/'metrics.json'
    if command == 'infer': return root/'validation'/'inference'/stamp/'prediction.json'
    if command == 'verify': return root/'validation'/'checks'/stamp/'verification.json'
    if command == 'supplement': return root/'validation'/'checks'/f'supplement_{stamp}'
    if command == 'optimize': return root/'validation'/'runs'/stamp
    raise ValueError('No output category for command '+command)
