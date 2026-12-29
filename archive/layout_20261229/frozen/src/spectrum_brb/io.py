"""Portable paths and explicit research artifact I/O."""
import hashlib
import json
from pathlib import Path
import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def _default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False, default=_default)+'\n', encoding='utf-8')


def write_jsonl(path, rows):
    with Path(path).open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=_default)+'\n')


def load_training_cache(folder):
    folder = Path(folder)
    with np.load(folder/'cache.npz', allow_pickle=False) as arrays:
        cache = {k: arrays[k] for k in arrays.files}
    cache['rows'] = read_jsonl(folder/'rows.jsonl')
    cache['temperatures'] = {int(k):v for k,v in read_json(folder/'temperatures.json').items()}
    n = len(cache['rows'])
    if len({r['sample_id'] for r in cache['rows']}) != n:
        raise ValueError('Duplicate training sample IDs')
    if not all(str(r['sample_id']).startswith('TRAIN_') for r in cache['rows']):
        raise ValueError('Training cache contains a non-training sample')
    for key in ['logs','weights','truth','fold']:
        if len(cache[key]) != n:
            raise ValueError('Training array alignment mismatch: '+key)
    return cache

