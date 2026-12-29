"""Migration checks on existing training predictions; never use sealed data."""
from pathlib import Path
import pickle
import unittest
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json,read_jsonl,load_training_cache
from spectrum_brb.inference.pooling import PowerPoolRuntime
from spectrum_brb.inference.system import observation
from spectrum_brb.inference.taxonomy import MODULE_IDS
from spectrum_brb.optimization.pcmaes import evaluate
from spectrum_brb.optimization.pool_parameters import comparison_key

ROOT=Path(__file__).resolve().parents[1]


class TestArchiveRegression(unittest.TestCase):
    def test_full_training_entry(self):
        cache=load_training_cache(ROOT/'data/training_oof')
        features=pd.read_csv(ROOT/'data/training/features.csv',float_precision='round_trip').set_index('sample_id')
        specs=[('Baseline',0,'initial'),('PoolOnly',20261104,'pool'),('PoolSensitivity',20261103,'joint')]
        for group,seed,name in specs:
            pars=read_json(ROOT/f'configs/inference_{name}.json')
            expected={r['sample_id']:r for r in read_jsonl(ROOT/f'outputs/validation/pool_baseline/predictions/TrainingOOF_{group}_{seed}_predictions.jsonl')}
            runtimes={}
            for fold in range(3):
                folder=ROOT/f'models/training_folds/fold{fold}'
                with (folder/'rf.pkl').open('rb') as handle:
                    forest=pickle.load(handle)
                runtimes[fold]=PowerPoolRuntime(forest,read_json(folder/'upstream.json'),
                    read_json(folder/'selected.json'),pars['theta'],pars['rho'])
            for row,fold in zip(cache['rows'],cache['fold']):
                sid=row['sample_id']
                result=runtimes[int(fold)].predict(observation(features.loc[sid].to_dict()),trace=True)
                self.assertEqual(result['ranking'],expected[sid]['ranking'])
                np.testing.assert_allclose([result['scores'][m] for m in MODULE_IDS],
                    expected[sid]['probabilities'],atol=1e-12,rtol=0)

    def test_archived_update_ranks_and_candidate_values(self):
        cache=load_training_cache(ROOT/'data/training_oof')
        cfg=read_json(ROOT/'configs/optimization.json')
        for mode,folder in [('pool','controls'),('joint','runs')]:
            for seed in cfg['seeds']:
                path=ROOT/'outputs/validation/pool_baseline'/folder/str(seed)
                rows=read_jsonl(path/'candidates.jsonl')
                updates=read_jsonl(path/'search_updates.jsonl')
                self.assertEqual(len(updates),80)
                for update in updates:
                    generation=update['generation']
                    batch=[r for r in rows if r['generation']==generation]
                    order=sorted(range(12),key=lambda i:comparison_key(batch[i]))
                    expected=[0]*12
                    for rank,i in enumerate(order):expected[i]=rank
                    self.assertEqual(update['solver_ranks'],expected)
                    raw=[r.get('raw_coordinates',r.get('raw_rho')) for r in batch]
                    np.testing.assert_allclose(update['raw_tell'],raw,atol=0,rtol=0)
                # Check initial, a projected sample, and a late candidate per run.
                samples=[rows[0],next(r for r in rows[1:] if r['projected']),rows[-1]]
                for row in samples:
                    raw=row.get('raw_coordinates',row.get('raw_rho'))
                    new=evaluate(cache,raw,cfg,mode,tuple(cfg['baseline_hits']))
                    self.assertAlmostEqual(new['objective'],row['objective'],places=12)
                    self.assertEqual(new['Top1_hits'],row['Top1_hits'])
                    self.assertEqual(new['Top3_hits'],row['Top3_hits'])


if __name__=='__main__':unittest.main()
