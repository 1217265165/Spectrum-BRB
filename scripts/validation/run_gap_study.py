"""One frozen P-CMA-ES study of interval-support gaps, without data regeneration."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle
import cma
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, write_json, write_jsonl, digest, load_training_cache
from spectrum_brb.inference.support_gaps import corrected_logs, fit_gaps, gap_penalties, GapPoolRuntime
from spectrum_brb.inference.pooling import aggregate
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES
from spectrum_brb.optimization.parameters import batch_predict, objective
from spectrum_brb.optimization.pool_parameters import comparison_key
from spectrum_brb.layout import verify_archived_hash
from spectrum_brb.evaluation.ranking import sample_metrics
from spectrum_brb.evaluation.chapters import ranked, paired, metrics


def probabilities(cache, coordinates, theta):
    z = np.clip(coordinates, 0., 1.)
    evidence = aggregate(corrected_logs(cache['logs'], cache['penalty'], z[3:]), cache['mask'], z[:3])
    p, local = np.zeros((len(evidence),16)), np.zeros((len(evidence),16))
    for fold, temperatures in cache['temperatures'].items():
        ix = np.flatnonzero(cache['fold'] == fold)
        p[ix], local[ix], _ = batch_predict(evidence[ix], cache['weights'][ix], theta, temperatures)
    return p, local


def evaluate(cache, raw, cfg):
    raw = np.asarray(raw,float)
    if raw.shape != (6,) or not np.isfinite(raw).all():
        raise ValueError('Expected six finite coordinates')
    z = np.clip(raw,0.,1.)
    p, _ = probabilities(cache,z,cfg['x0'])
    result = objective(p,cache['truth'],cfg['x0'],cfg['x0'],**cfg['coefficients']['Full'])
    n = len(p)
    n1,n3 = round(result['Top1']*n),round(result['Top3']*n)
    deficit = (max(0,cfg['baseline_hits'][0]-n1)+max(0,cfg['baseline_hits'][1]-n3))/n
    rp,rg = float(np.mean(z[:3]**2)),float(np.mean(z[3:]**2))
    result.update(original_objective=result['objective'],R_pool=rp,R_gap=rg,
        weighted_pool=.001*rp,weighted_gap=.001*rg,objective=result['objective']+.001*(rp+rg),
        Top1_hits=n1,Top3_hits=n3,feasible=deficit==0,normalized_deficit=deficit,
        raw_coordinates=raw.tolist(),projected_coordinates=z.tolist(),rho=z[:3].tolist(),eta=z[3:].tolist(),
        projected=bool(np.any(raw!=z)),coordinate_displacement=float(np.linalg.norm(z)))
    return result


def full_replay(root, cache, coordinates, frame, gaps_by_fold, development=False):
    """Every observation enters the formal upstream path, without truth or ID."""
    cfg = read_json(root/'configs/optimization.json')
    expected, _ = probabilities(cache,coordinates,cfg['x0'])
    actual = np.zeros_like(expected)
    for fold in cache['temperatures']:
        model = root/'models/frozen' if development else root/f'models/training_folds/fold{fold}'
        with (model/'rf.pkl').open('rb') as handle:
            forest=pickle.load(handle)
        runtime=GapPoolRuntime(forest,read_json(model/'upstream.json'),read_json(model/'selected.json'),
                              cfg['x0'],coordinates[:3],coordinates[3:],gaps_by_fold[fold])
        for i in np.flatnonzero(cache['fold']==fold):
            fields = frame.loc[cache['rows'][i]['sample_id']].to_dict()
            result=runtime.predict(fields)
            actual[i]=[result['scores'].get(m,0.) for m in MODULE_IDS]
            order=[m for m in sorted(MODULE_IDS,key=lambda m:(-actual[i,MODULE_IDS.index(m)],m))
                   if actual[i,MODULE_IDS.index(m)]>0]
            assert result['ranking']==order
    np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=0)
    np.testing.assert_array_equal(np.argsort(-actual,axis=1,kind='stable'),
                                  np.argsort(-expected,axis=1,kind='stable'))
    return dict(n=len(actual),max_score_error=float(np.max(np.abs(actual-expected))),rankings_equal=True)


def save_predictions(out, scope, label, seed, cache, z, cfg):
    p, local=probabilities(cache,z,cfg['x0'])
    summary, rows, _=sample_metrics(p,cache['truth'],cache['rows'],local)
    write_jsonl(out/f'{scope}_{label}_{seed}_predictions.jsonl',rows)
    return dict(scope=scope,group=label,seed=seed,**summary,
                Top1_percent=100*summary['Top1'],Top3_percent=100*summary['Top3']),rows


def run(root, prepared, out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=read_json(root/'configs/optimization.json')
    cache=load_training_cache(root/'data/training_oof')
    with np.load(prepared/'penalties.npz',allow_pickle=False) as z: cache['penalty']=z['penalty']
    preflight=read_json(prepared/'preflight.json')
    for name,sha in preflight['source_hashes'].items(): verify_archived_hash(root,name,sha)
    assert preflight['gap_count']>0
    gap_models={f:read_json(prepared/f'fold{f}_gaps.json') for f in range(3)}
    train_features=pd.read_csv(root/'data/training/features.csv',float_precision='round_trip').set_index('sample_id')
    protocol=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),config=cfg,
        parameterization='rho[3], eta[3]; prior=1 and gamma=1.5 fixed',
        gap_rule='Adjacent gap > 3*s, endpoints within original P10/P90; at most 2, each cluster >=5',
        scale='max(normal P90-P10, .1*route P90-P10, 1e-12), fold-training only',
        correction='log(mu_new)=log(mu_old)-eta*.5*min(distance_to_nearest_gap_endpoint/s,40)^2 inside gaps only',
        objective='Original J + .001*mean(rho^2) + .001*mean(eta^2)',
        comparison='Feasible Top1>=278 and Top3>=395; deficit; J; evaluation index',
        initial=[0.]*6,fixed_control=[0.]*3+[.5]*3,bounds=[0,1],sigma=.3,CMA_stds=[1/3]*6,
        marginal_std=[.1]*6,population=12,generations=80,seeds=cfg['seeds'],new_candidates=2880,
        projection='Evaluate clipped coordinates; tell raw coordinates and ordinal ranks',
        development_gate='Training winner is feasible, improves J and at least one baseline hit count; otherwise stop',
        cross_seed_selection='Minimum training objective, then ascending seed; never development',
        interpretation='New empirical support correction, not an expert calibrated number or original model reproduction',
        input_hashes=preflight['source_hashes'],
        prepared_hashes={p.name:digest(p) for p in prepared.iterdir() if p.is_file()},
        code_hashes={str(p.relative_to(root)):digest(p) for p in
                     list((root/'src/spectrum_brb').rglob('*.py'))+[Path(__file__)]},
        cma_version=cma.__version__,test_read=False)
    write_json(out/'protocol.json',protocol)
    initial=evaluate(cache,np.zeros(6),cfg)
    assert [initial['Top1_hits'],initial['Top3_hits']]==cfg['baseline_hits']
    regression=full_replay(root,cache,np.zeros(6),train_features,gap_models)
    write_json(out/'initial_full_entry_regression.json',regression)
    records_all=[]
    winners=[]
    for seed in cfg['seeds']:
        folder=out/'runs'/str(seed);folder.mkdir(parents=True)
        es=cma.CMAEvolutionStrategy(np.zeros(6),.3,dict(seed=seed,popsize=12,CMA_stds=[1/3]*6,
            CMA_diagonal=True,verbose=-9,verb_log=0,verb_disp=0,maxiter=80))
        np.testing.assert_allclose(es.stds,.1,atol=1e-12,rtol=0)
        records=[];updates=[];best=None
        def measure(raw,generation):
            nonlocal best
            row=dict(seed=seed,generation=generation,evaluation=len(records),**evaluate(cache,raw,cfg))
            if best is None or comparison_key(row)<comparison_key(best): best=dict(row)
            row.update(selected_evaluation=best['evaluation'],selected_objective=best['objective'])
            records.append(row)
            return row
        measure(np.zeros(6),0)
        for generation in range(1,81):
            samples=es.ask();batch=[measure(z,generation) for z in samples]
            order=sorted(range(12),key=lambda i:comparison_key(batch[i]));ranks=[0]*12
            for rank,i in enumerate(order):ranks[i]=rank
            for row,rank in zip(batch,ranks):row['solver_rank']=rank
            before=es.mean.copy();sigma=float(es.sigma);es.tell(samples,ranks)
            updates.append(dict(generation=generation,raw_tell=samples,solver_ranks=ranks,
                mean_before=before,mean_after=es.mean.copy(),sigma_before=sigma,sigma_after=float(es.sigma),
                population_mean_objective=float(np.mean([r['objective'] for r in batch])),
                selected_objective=best['objective'],selected_evaluation=best['evaluation']))
        assert best['feasible'] and (best['evaluation']==0 or best['objective']<initial['objective'])
        best['projection_rate']=float(np.mean([r['projected'] for r in records[1:]]))
        write_jsonl(folder/'candidates.jsonl',records);write_jsonl(folder/'search_updates.jsonl',updates)
        write_json(folder/'selected.json',best);winners.append(best)
        print('Completed',seed,best['evaluation'],best['Top1_hits'],best['Top3_hits'],flush=True)
    winner=min(winners,key=lambda x:(x['objective'],x['seed']))
    gate=winner['objective']<initial['objective'] and winner['feasible'] and (
        winner['Top1_hits']>initial['Top1_hits'] or winner['Top3_hits']>initial['Top3_hits'])
    write_json(out/'selection_freeze.json',dict(selected=winner,gate_passed=gate,
        utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=digest(out/'protocol.json'),
        selected_file_sha256=digest(out/'runs'/str(winner['seed'])/'selected.json'),development_read=False,test_read=False))
    pred=out/'predictions';pred.mkdir()
    configurations=[('Baseline',0,np.zeros(6)),('FixedGap',0,np.r_[np.zeros(3),np.ones(3)*.5])]
    configurations += [('GapLearned',r['seed'],np.array(r['projected_coordinates'])) for r in winners]
    pool=read_json(root/'outputs/validation/pool_baseline/controls/20261104/selected.json')
    configurations.append(('ArchivedPool',20261104,np.r_[pool['rho'],np.zeros(3)]))
    performance=[];by_fold=[]
    for label,seed,z in configurations:
        row,entries=save_predictions(pred,'training',label,seed,cache,z,cfg);performance.append(row)
        e=ranked(pd.DataFrame(entries));e['fold']=cache['fold']
        for fold,part in e.groupby('fold'):by_fold.append(dict(group=label,seed=seed,fold=fold,**metrics(part)))
    write_json(out/'selected_training_replay.json',full_replay(root,cache,np.array(winner['projected_coordinates']),
                                                             train_features,gap_models))
    pd.DataFrame(by_fold).to_csv(out/'training_fold_metrics.csv',index=False)
    if gate:
        # All six configurations are already fixed before the first development read.
        mf=pd.read_csv(root/'data/training/manifest.csv').set_index('sample_id')
        full_train=mf.join(train_features,validate='one_to_one')
        upstream=read_json(root/'models/frozen/upstream.json')
        gaps=fit_gaps(full_train,upstream['module_model'])
        write_json(out/'full_training_gap_model.json',gaps)
        dev_features=pd.read_csv(root/'data/development/features.csv',float_precision='round_trip').set_index('sample_id')
        dev_manifest=pd.read_csv(root/'data/development/manifest.csv')
        dev_rows=dev_manifest[dev_manifest.fault_module_id.isin(MODULE_IDS)].copy()
        ids=dev_rows.sample_id.tolist()
        observations=dev_features.loc[ids].to_dict('records')
        logs,mask,penalties=gap_penalties(observations,upstream['module_model'],gaps)
        with (root/'models/frozen/rf.pkl').open('rb') as handle:forest=pickle.load(handle)
        selected=read_json(root/'models/frozen/selected.json')
        runtime=GapPoolRuntime(forest,upstream,selected,cfg['x0'],[0]*3,[0]*3,gaps)
        weights=[]
        for observation in observations:
            result=runtime.predict(observation,trace=True)
            weights.append([sum(result['scores'].get(m,0.) for m in modules) for modules in ROUTES.values()])
        dev=dict(logs=logs,mask=mask,penalty=penalties,weights=np.array(weights),fold=np.zeros(len(ids),int),
            truth=np.array([MODULE_IDS.index(m) for m in dev_rows.fault_module_id]),
            rows=[dict(sample_id=r.sample_id,truth=r.fault_module_id,module_name=r.module_name) for r in dev_rows.itertuples()],
            temperatures={0:selected['temperatures']})
        replay={}
        for label,seed,z in configurations:
            replay[f'{label}_{seed}']=full_replay(root,dev,z,dev_features,{0:gaps},development=True)
            row,_=save_predictions(pred,'development',label,seed,dev,z,cfg);performance.append(row)
        # The unchanged baselines are independently recounted from the saved full-entry outputs.
        for label,seed,oldgroup,oldseed in [('Baseline',0,'Baseline',0),('ArchivedPool',20261104,'PoolOnly',20261104)]:
            old={r['sample_id']:r for r in read_jsonl(root/f'outputs/validation/pool_baseline/predictions/development_{oldgroup}_{oldseed}_predictions.jsonl')}
            new=read_jsonl(pred/f'development_{label}_{seed}_predictions.jsonl')
            assert all(r['ranking']==old[r['sample_id']]['ranking'] for r in new)
        write_json(out/'development_full_entry_replay.json',replay)
    pd.DataFrame(performance).to_csv(out/'performance.csv',index=False)
    pairs=[];groups=[];individual=[]
    for scope in ('training','development'):
        basepath=pred/f'{scope}_Baseline_0_predictions.jsonl'
        if not basepath.exists():continue
        base=ranked(pd.DataFrame(read_jsonl(basepath)))
        for label,seed,z in configurations[1:]:
            other=ranked(pd.DataFrame(read_jsonl(pred/f'{scope}_{label}_{seed}_predictions.jsonl')))
            pairs += [dict(scope=scope,group=label,seed=seed,**r) for r in paired(base,other,label)]
            for kind,column in [('module','truth'),('subnet','true_state')]:
                for value,part in other.groupby(column):
                    b=base[base[column]==value]
                    groups += [dict(scope=scope,group=label,seed=seed,kind=kind,value=value,**r) for r in paired(b,part,label)]
            b=base.set_index('sample_id')
            for r in other.itertuples():
                old=b.loc[r.sample_id]
                individual.append(dict(scope=scope,group=label,seed=seed,sample_id=r.sample_id,truth=r.truth,
                    baseline_top1=bool(old.hit1),new_top1=r.hit1,baseline_top3=bool(old.hit3),new_top3=r.hit3,
                    baseline_local_rank=int(old.local_rank),new_local_rank=r.local_rank,
                    baseline_cross_failure=bool(old.cross_failure),new_cross_failure=r.cross_failure))
    for name,rows in [('paired_metrics',pairs),('grouped_pairs',groups),('paired_samples',individual)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    write_json(out/'completion.json',dict(new_searches=3,new_candidates=2880,selected_seed=winner['seed'],
        development_evaluated=gate,reserved_test_read=False,generator_changed=False,formal_model_replaced=False))
    print(pd.DataFrame(performance)[['scope','group','seed','Top1_percent','Top3_percent','MRR']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.root,args.prepared,args.out)
