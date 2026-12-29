"""Train-only construction and regression gate; no search or dev data access."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, write_json, load_training_cache, digest
from spectrum_brb.inference.support_gaps import fit_gaps, gap_penalties


def prepare(root, out):
    out.mkdir(parents=True, exist_ok=False)
    manifest = pd.read_csv(root/'data/training/manifest.csv')
    features = pd.read_csv(root/'data/training/features.csv', float_precision='round_trip')
    frame = manifest.merge(features, on='sample_id', validate='one_to_one').set_index('sample_id')
    cache = load_training_cache(root/'data/training_oof')
    isolation = read_json(root/'data/training_oof/isolation.json')
    penalty = np.zeros_like(cache['logs'])
    diagnostics, checks = [], []
    sources = [root/'data/training/manifest.csv', root/'data/training/features.csv',
               root/'data/training_oof/cache.npz', root/'data/training_oof/rows.jsonl',
               root/'data/training_oof/isolation.json']
    for fold in range(3):
        source = root/f'models/training_folds/fold{fold}/upstream.json'
        sources.append(source)
        upstream = read_json(source)
        record = next(x for x in isolation if x['fold'] == fold)
        fit_ids = record['fit_ids']
        ix = np.flatnonzero(cache['fold'] == fold)
        ids = [cache['rows'][i]['sample_id'] for i in ix]
        assert not set(fit_ids) & set(record['holdout_ids'])
        assert set(ids) <= set(record['holdout_ids'])
        model = upstream['module_model']
        gaps = fit_gaps(frame.loc[fit_ids], model)
        logs, mask, values = gap_penalties(frame.loc[ids].to_dict('records'), model, gaps)
        np.testing.assert_allclose(logs, cache['logs'][ix], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(mask, cache['mask'])
        penalty[ix] = values
        write_json(out/f'fold{fold}_gaps.json', gaps)
        checks.append(dict(fold=fold, fit_ids=fit_ids, holdout_ids=record['holdout_ids'],
                           intersection=[], log_regression_max_abs=float(np.max(np.abs(logs-cache['logs'][ix]))),
                           heldout_rows_affected=int(np.any(values > 0, axis=(1,2)).sum())))
        for mid, refs in gaps['profiles'].items():
            for feature, ref in refs.items():
                diagnostics.append(dict(fold=fold, module=mid, feature=feature, scale=ref['scale'],
                                        gaps=len(ref['gaps']), training_n=ref['training_n']))
    np.savez_compressed(out/'penalties.npz', penalty=penalty)
    pd.DataFrame(diagnostics).to_csv(out/'gap_inventory.csv', index=False)
    write_json(out/'isolation_regression.json', checks)
    write_json(out/'preflight.json', dict(training_rows=len(cache['rows']),
        gap_count=sum(r['gaps'] for r in diagnostics), affected_rows=int(np.any(penalty>0,axis=(1,2)).sum()),
        source_hashes={str(p.relative_to(root)):digest(p) for p in sources},
        development_read=False, test_read=False, searched_candidates=0))
    print(read_json(out/'preflight.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.out)
