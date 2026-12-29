"""Recompute a finished study from its inputs, without fitting or searching."""
import argparse
from pathlib import Path
import numpy as np
from spectrum_brb.io import read_json, read_jsonl, write_json, load_training_cache, digest
from spectrum_brb.optimization.pool_parameters import comparison_key
from scripts.validation.run_gap_study import evaluate


def verify(root, prepared, run, output):
    cfg=read_json(root/'configs/optimization.json')
    cache=load_training_cache(root/'data/training_oof')
    with np.load(prepared/'penalties.npz',allow_pickle=False) as z:cache['penalty']=z['penalty']
    winners=[];count=0
    for seed in cfg['seeds']:
        folder=run/'runs'/str(seed)
        records=read_jsonl(folder/'candidates.jsonl');updates=read_jsonl(folder/'search_updates.jsonl')
        assert len(records)==961 and len(updates)==80
        best=records[0]
        for i,r in enumerate(records):
            assert r['evaluation']==i
            new=evaluate(cache,r['raw_coordinates'],cfg)
            for key in ['Top1_hits','Top3_hits','feasible','projected']:
                assert new[key]==r[key]
            for key in ['objective','empirical','rank_loss','R_pool','R_gap','coordinate_displacement']:
                np.testing.assert_allclose(new[key],r[key],atol=1e-13,rtol=0)
            best=min((best,r),key=comparison_key)
            assert best['evaluation']==r['selected_evaluation']
            count+=1
        assert best['evaluation']==read_json(folder/'selected.json')['evaluation']
        for g,update in enumerate(updates,1):
            batch=records[1+(g-1)*12:1+g*12]
            order=sorted(range(12),key=lambda j:comparison_key(batch[j]));ranks=[0]*12
            for rank,j in enumerate(order):ranks[j]=rank
            assert ranks==update['solver_ranks']
            np.testing.assert_array_equal(update['raw_tell'],[r['raw_coordinates'] for r in batch])
        winners.append(best)
    winner=min(winners,key=lambda r:(r['objective'],r['seed']))
    frozen=read_json(run/'selection_freeze.json')
    assert winner['seed']==frozen['selected']['seed']==20261105
    assert digest(run/'protocol.json')==frozen['protocol_sha256']
    prediction_sets=[]
    for path in sorted((run/'predictions').glob('*.jsonl')):
        rows=read_jsonl(path)
        assert len(rows)==len({r['sample_id'] for r in rows})
        for r in rows:
            rank=r['ranking'].index(r['truth'])+1 if r['truth'] in r['ranking'] else 17
            assert r['Top1']==(rank==1) and r['Top3']==(rank<=3)
            np.testing.assert_allclose(r['MRR'],1/rank if rank<=16 else 0,atol=1e-14,rtol=0)
        prediction_sets.append(dict(file=path.name,n=len(rows),Top1_hits=sum(r['Top1'] for r in rows),
                                    Top3_hits=sum(r['Top3'] for r in rows)))
    result=dict(status='passed',recomputed_candidates=count,new_searches=0,
                selected_seed=winner['seed'],selection_uses_development=False,
                prediction_sets=prediction_sets,test_read=False)
    write_json(output,result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    verify(a.root,a.prepared,a.run,a.output)
