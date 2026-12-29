"""Recount all archived candidates, selections and predictions; no search."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, write_json, digest
from spectrum_brb.optimization.gap_sensitivity import evaluate
from spectrum_brb.optimization.pool_parameters import comparison_key
from spectrum_brb.layout import verify_archived_hash
from scripts.validation.run_gap_sensitivity import training, replay


def verify(root, parent, run, output):
    cfg, source, cache = training(root,parent)
    protocol = read_json(run/'protocol.json')
    provenance=[verify_archived_hash(root,file,expected) for key in ['input_hashes','code_hashes']
                for file,expected in protocol[key].items()]
    fixed = source['weighted_pool']+source['weighted_gap']
    hits = [source['Top1_hits'],source['Top3_hits']]
    winners, all_records = [], []
    for seed in cfg['seeds']:
        folder = run/'runs'/str(seed)
        rows = read_jsonl(folder/'candidates.jsonl'); updates = read_jsonl(folder/'search_updates.jsonl')
        assert len(rows)==961 and len(updates)==80
        best = rows[0]
        for i, row in enumerate(rows):
            assert i == row['evaluation']
            actual = evaluate(cache,row['raw_coordinates'],cfg,hits,fixed)
            for key in ['feasible','Top1_hits','Top3_hits','projected']: assert actual[key]==row[key]
            for key in ['objective','empirical','rank_loss','R_gamma','displacement','normalized_deficit']:
                np.testing.assert_allclose(actual[key],row[key],atol=1e-13,rtol=0)
            np.testing.assert_array_equal(actual['theta'],row['theta'])
            best = min((best,row),key=comparison_key)
            assert row['selected_evaluation']==best['evaluation']
            np.testing.assert_allclose(row['selected_objective'],best['objective'],atol=1e-13,rtol=0)
        selected = read_json(folder/'selected.json')
        assert selected['evaluation']==best['evaluation']
        np.testing.assert_allclose(selected['projection_rate'],np.mean([r['projected'] for r in rows[1:]]),atol=1e-13,rtol=0)
        for generation, update in enumerate(updates,1):
            batch=rows[1+(generation-1)*12:1+generation*12]
            order=sorted(range(12),key=lambda i:comparison_key(batch[i]));ranks=[0]*12
            for rank,i in enumerate(order):ranks[i]=rank
            assert ranks==update['solver_ranks']==[r['solver_rank'] for r in batch]
            np.testing.assert_array_equal(update['raw_tell'],[r['raw_coordinates'] for r in batch])
            np.testing.assert_allclose(update['population_mean_objective'],np.mean([r['objective'] for r in batch]),atol=1e-13,rtol=0)
        winners.append(best);all_records.extend(rows)
    freeze=read_json(run/'selection_freeze.json')
    selected=min(winners,key=lambda r:(r['objective'],r['seed']))
    assert selected['seed']==freeze['selected']['seed']
    assert digest(run/'protocol.json')==freeze['protocol_sha256']
    assert digest(run/f'runs/{selected["seed"]}/selected.json')==freeze['selected_file_sha256']
    predictions=[]
    for path in sorted((run/'predictions').glob('*.jsonl')):
        entries=read_jsonl(path);assert len(entries)==len({r['sample_id'] for r in entries})
        for r in entries:
            order=np.argsort(-np.array(r['probabilities']),kind='stable')
            from spectrum_brb.inference.taxonomy import MODULE_IDS
            assert r['ranking']==[MODULE_IDS[i] for i in order if r['probabilities'][i]>0]
            rank=r['ranking'].index(r['truth'])+1 if r['truth'] in r['ranking'] else 17
            assert r['Top1']==(rank==1) and r['Top3']==(rank<=3)
            np.testing.assert_allclose(r['MRR'],1/rank if rank<=16 else 0,atol=1e-14,rtol=0)
        predictions.append(dict(file=path.name,n=len(entries),Top1_hits=sum(r['Top1'] for r in entries),Top3_hits=sum(r['Top3'] for r in entries)))
    # Validate a noninitial candidate through the full observation entry as well.
    probe=min((r for r in all_records if r['evaluation']>0),key=lambda r:(r['objective'],r['seed'],r['evaluation']))
    frame=pd.read_csv(root/'data/training/features.csv',float_precision='round_trip').set_index('sample_id')
    gaps={f:read_json(parent/f'preflight_roundtrip/fold{f}_gaps.json') for f in range(3)}
    full=replay(root,cache,probe['theta'],source,frame,gaps)
    isolation=read_json(root/'data/training_oof/isolation.json')
    # The original reference-fit isolation is reused, never refitted on OOF rows.
    intersection=[]
    for item in isolation:
        overlap=set(item['fit_ids']) & set(item['holdout_ids'])
        assert not overlap
        intersection.append(dict(fold=item['fold'],fit_n=len(item['fit_ids']),holdout_n=len(item['holdout_ids']),intersection_n=0))
    assert not list((run/'predictions').glob('development*'))
    result=dict(status='passed',recomputed_records=len(all_records),new_searches=0,selected_seed=selected['seed'],
        selected_initial=all(r['evaluation']==0 for r in winners),prediction_sets=predictions,
        noninitial_full_entry=dict(seed=probe['seed'],evaluation=probe['evaluation'],**full),
        inherited_reference_isolation=intersection,development_read=False,test_read=False,
        archived_provenance=provenance)
    write_json(output,result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();verify(a.root,a.parent,a.run,a.output)
