"""Independent checks of the packaged archive, without fitting or searching."""
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, load_training_cache
from spectrum_brb.optimization.pcmaes import evaluate
from spectrum_brb.optimization.cached import predict
from spectrum_brb.optimization.pool_parameters import comparison_key
from spectrum_brb.evaluation.ranking import sample_metrics


def verify(root):
    cache=load_training_cache(root/'data/training_oof')
    cfg=read_json(root/'configs/optimization.json')
    archive=root/'outputs/validation/pool_baseline'
    perf=pd.read_csv(archive/'performance.csv')
    checks=[]
    for _,r in perf.iterrows():
        scope='TrainingOOF' if r.scope=='TrainingOOF' else 'development'
        rows=read_jsonl(archive/'predictions'/f'{scope}_{r.group}_{r.seed}_predictions.jsonl')
        assert len(rows)==r.n and len({x['sample_id'] for x in rows})==len(rows)
        hit1=sum(x['ranking'][:1]==[x['truth']] for x in rows)
        hit3=sum(x['truth'] in x['ranking'][:3] for x in rows)
        mrr=np.mean([1/(x['ranking'].index(x['truth'])+1) if x['truth'] in x['ranking'] else 0 for x in rows])
        assert hit1==r.Top1_hits and hit3==r.Top3_hits
        assert abs(mrr-r.MRR)<1e-12
        checks.append(dict(scope=r.scope,group=r.group,seed=int(r.seed),n=len(rows),
                           Top1_percent=100*hit1/len(rows),Top3_percent=100*hit3/len(rows),MRR=float(mrr)))
    base=evaluate(cache,np.zeros(3),cfg,'pool')
    baseline=(base['Top1_hits'],base['Top3_hits'])
    assert list(baseline)==cfg['baseline_hits']
    selected=[]
    for mode,folder in [('pool','controls'),('joint','runs')]:
        for seed in cfg['seeds']:
            path=archive/folder/str(seed)
            rows=read_jsonl(path/'candidates.jsonl')
            old=read_json(path/'selected.json')
            assert len(rows)==961 and min(rows,key=comparison_key)['evaluation']==old['evaluation']
            z=old['rho'] if mode=='pool' else old['rho']+old['theta'][16:]
            new=evaluate(cache,z,cfg,mode,baseline)
            assert abs(new['objective']-old['objective'])<1e-12
            assert (new['Top1_hits'],new['Top3_hits'])==(old['Top1_hits'],old['Top3_hits'])
            selected.append(dict(mode=mode,seed=seed,evaluation=old['evaluation'],objective=new['objective']))
    return dict(status='passed',training_rows=len(cache['rows']),archived_runs=6,new_searches=0,
                new_development_predictions=0,test_read=False,performance=checks,selected=selected)

