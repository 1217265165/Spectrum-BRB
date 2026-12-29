"""One six-dimensional search, with a fixed nested training holdout gate."""
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import sys
import pickle
import shutil
import numpy as np
import pandas as pd
import cma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import run_sa16_rule_pcma as io
from tools.run_sa16_power_pool import predict
from tools.run_sa16_top3_objective import sample_metrics
from tools.run_sa16_rule_blend import group_pairs
from BRB.sa16_power_pool import log_memberships, PowerPoolRuntime
from BRB.sa16_ch4 import objective
from BRB.sa16_ch4_runtime import SA16Chapter4Runtime
from BRB.sa16_system_repair import observation
from BRB.sa16_pool_sensitivity import decode, initial_coordinates, comparison_key, advancement

NESTED = ROOT/'Output/sa16_nested_selection_20261207_v2'
PRIOR = ROOT/'Output/sa16_power_pool_20261213_143904'
OUTER = 0
DEV_ALLOWED = False


def guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    p = os.fsdecode(args[0]).replace('\\', '/').lower()
    name = Path(p).name
    if name in ['features_test.csv', 'test_manifest.csv', 'formal_sample_manifest.csv', 'formal_curves.npz'] or '/predictions/test' in p:
        raise PermissionError('Reserved test remains sealed')
    if not DEV_ALLOWED and (name in ['features_validation.csv', 'validation_manifest.csv'] or name.startswith('development_')):
        raise PermissionError('Development is blocked until the frozen training holdout gate passes')


def sources():
    paths = [Path(__file__), ROOT/'BRB/sa16_pool_sensitivity.py', ROOT/'tests/test_sa16_pool_sensitivity.py',
             ROOT/'BRB/sa16_power_pool.py', ROOT/'BRB/sa16_ch4.py', ROOT/'BRB/sa16_ch4_runtime.py',
             ROOT/'BRB/sa16_adapter.py', ROOT/'BRB/sa16_route_revision.py', ROOT/'BRB/sa16_response_score_dev.py',
             ROOT/'tools/run_sa16_power_pool.py', ROOT/'tools/run_sa16_top3_objective.py',
             ROOT/'tools/run_sa16_rule_pcma.py', ROOT/'tools/run_sa16_rule_blend.py',
             io.OLD/'features_train.csv', io.DATA/'train_manifest.csv', io.FOLDS/'outer_assignments.csv',
             NESTED/f'outer{OUTER}'/'inner_assignments.csv', PRIOR/'protocol.json']
    for j in range(3):
        folder = NESTED/f'outer{OUTER}'/f'inner_model{j}'
        paths += [folder/n for n in ['upstream.json', 'selected.json', 'rf.pkl', 'fit_ids.json',
                  'heldout_ids.json', 'system_split.csv', 'local_split.csv', 'model_hashes.json']]
    paths += [io.FOLDS/f'fold{OUTER}'/n for n in ['upstream.json', 'selected.json', 'rf.pkl', 'model_hashes.json']]
    paths += [NESTED/f'outer{OUTER}'/'inner_cache'/n for n in ['cache.npz', 'rows.jsonl', 'temperatures.json']]
    return paths


def verify_sources(out):
    p = io.readj(out/'protocol.json')
    assert io.sha(out/'protocol.json') == io.readj(out/'protocol_hash.json')['sha256']
    for name, digest in p['source_hashes'].items():
        assert io.sha(name) == digest, name
    return p


def load_train():
    frame = pd.read_csv(io.DATA/'train_manifest.csv').merge(
        pd.read_csv(io.OLD/'features_train.csv', float_precision='round_trip'), on='sample_id', validate='one_to_one')
    assert len(frame) == 600 and set(frame.split) == {'train'}
    return frame.set_index('sample_id', drop=False)


def model(folder):
    return (pickle.loads((folder/'rf.pkl').read_bytes()), io.readj(folder/'upstream.json'), io.readj(folder/'selected.json'))


def save_cache(out, name, cache):
    np.savez_compressed(out/(name+'.npz'), **{k: cache[k] for k in ['logs', 'mask', 'weights', 'truth', 'fold']})
    io.jsonl(out/(name+'_rows.jsonl'), cache['rows'])
    io.dump(out/(name+'_temperatures.json'), cache['temperatures'])


def read_cache(out, name='inner'):
    cache = dict(np.load(out/(name+'.npz')))
    cache.update(rows=io.jl(out/(name+'_rows.jsonl')),
                 temperatures={int(k): v for k,v in io.readj(out/(name+'_temperatures.json')).items()})
    return cache


def build_cache(frame, assignment, folders, center, out, name):
    logs, weights, rows, folds, full, checks = [], [], [], [], [], []
    temperatures = {}
    mask0 = None
    for j, folder in folders.items():
        forest, up, sel = model(folder)
        temperatures[j] = sel['temperatures']
        ids = assignment[assignment.fold == j].sample_id.tolist()
        part = frame.loc[ids]
        part = part[part.fault_module_id.isin(io.MODULE_IDS)]
        observations = [observation(r) for r in part.to_dict('records')]
        a, mask = log_memberships(observations, up['module_model'])
        if mask0 is not None:
            np.testing.assert_array_equal(mask0, mask)
        mask0 = mask
        base = SA16Chapter4Runtime(forest, up, sel, center)
        runtime = PowerPoolRuntime(forest, up, sel, center, [0]*3)
        for rec, obs, log in zip(part.to_dict('records'), observations, a):
            b, p = base.predict(obs, True), runtime.predict(obs, True)
            error = max(abs(b['scores'][m]-p['scores'][m]) for m in io.MODULE_IDS)
            assert error < 1e-12 and b['ranking'] == p['ranking'] and b['status'] == p['status']
            assert b['trace']['active_routes'] == p['trace']['active_routes']
            assert b['trace']['effective_weights'] == p['trace']['effective_weights']
            row = dict(sample_id=rec['sample_id'], truth=rec['fault_module_id'], module_name=rec['module_name'],
                       true_state=rec['system_state'], fold=j)
            rows.append(row); logs.append(log); folds.append(j)
            weights.append([p['trace']['effective_weights'].get(s, 0.) for s in io.ROUTES])
            full.append(dict(**row, **p))
            checks.append(dict(sample_id=row['sample_id'], error=error, equal_ranking=True, equal_status=True, upstream_equal=True))
    cache = dict(logs=np.array(logs), mask=mask0, weights=np.array(weights), rows=rows, fold=np.array(folds),
                 truth=np.array([io.MODULE_IDS.index(r['truth']) for r in rows]), temperatures=temperatures)
    p, _ = predict(cache, center, [0]*3)
    np.testing.assert_allclose(p, [[r['scores'][m] for m in io.MODULE_IDS] for r in full], atol=1e-12, rtol=0)
    save_cache(out, name, cache)
    io.jsonl(out/(name+'_initial_full.jsonl'), full)
    io.csv(out/(name+'_regression.csv'), checks)
    return cache


def evaluate(cache, z, cfg, base=None):
    theta, rho, projected = decode(z, cfg['x0'])
    p, _ = predict(cache, theta, rho)
    m = objective(p, cache['truth'], theta, cfg['x0'], **cfg['coefficients']['Full'])
    n = len(p)
    n1, n3 = round(m['Top1']*n), round(m['Top3']*n)
    b1, b3 = (n1, n3) if base is None else (base['Top1_hits'], base['Top3_hits'])
    deficit = (max(0,b1-n1)+max(0,b3-n3))/n
    m.update(original_objective=m['objective'], R_pool=float(np.mean(rho**2)),
             weighted_pool=float(.001*np.mean(rho**2)), objective=m['objective']+.001*float(np.mean(rho**2)),
             Top1_hits=n1, Top3_hits=n3, feasible=deficit==0, normalized_deficit=deficit,
             theta=theta.tolist(), rho=rho.tolist(), projected_coordinates=projected.tolist(),
             six_displacement=float(np.linalg.norm(projected-initial_coordinates(cfg['x0']))))
    return m


def prepare():
    out = ROOT/'Output'/('sa16_pool_sensitivity_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    cfg = io.readj(PRIOR/'protocol.json')['source_config']
    assert cfg['seeds'] == [20261103,20261104,20261105]
    scales = [1/3]*3 + list(cfg['CMA_stds'][-3:])
    protocol = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), source_config=cfg,
        method='Six dimensions: three direct power-pool strengths followed by three original sensitivities; all 16 priors frozen.',
        coordinates=['rho_amp','rho_freq','rho_ref','gamma_amp','gamma_freq','gamma_ref'],
        initial=initial_coordinates(cfg['x0']).tolist(), bounds=[[0,1]]*3+[[.1,5]]*3,
        formula='mu unchanged; E_m=1+3(mean_j mu_mj^(1-rho_r))^(1/(1-rho_r)); geometric endpoint at rho=1. Prior * E^gamma -> original floor -> T -> route mixture.',
        objective='Original J + .001 mean(rho^2); frozen priors have zero displacement penalty; original gamma regularizer and center unchanged.',
        comparison='Relative to SAME inner-model baseline: both hit counts nondecreasing; feasible minimum J; infeasible normalized sum of deficits then J; evaluation index ties; initial always included and strict J improvement to update.',
        across_seeds='Minimum feasible inner J, then seed. Holdout never selects a seed or parameters.',
        gate='Selected seed AND mean over all three seeds each require holdout Top1 >= same-model baseline AND Top3 > baseline. Failure stops before development.',
        training='Reuse nested outer0, fixed by numeric index before new results. 400 train samples with 320 anomalous inner OOF; 200 outer holdout with 160 anomalies. Only inner OOF used for search.',
        scope='One fixed training-internal holdout, not three outer folds and not an independent test; historically used training data. No claim of cross-fold robustness.',
        budget=dict(seeds=cfg['seeds'],generations=80,population=12,new_per_seed=960,total_new=2880,
                    no_full_train_refit_or_second_search=True),
        sampling=dict(sigma=cfg['sigma0'], CMA_stds=scales, expected_marginal=(cfg['sigma0']*np.array(scales)).tolist(), diagonal=cfg['CMA_diagonal']),
        projection='rho [0,1], gamma [.1,5]; projected params used for inference, raw sampled six coordinates with ordinal ranks passed to tell.',
        development='Only if frozen holdout gate passes. Evaluate all three frozen configs using original full-train upstream; selected config unchanged. No extra all-training search. Dev previously used in research, not independent test.',
        controls='Same-model initial baseline at both stages. Earlier PoolOnly and JointPool used 480 OOF, so historical numbers are not a matched causal control for this 320-OOF protocol.',
        knowledge='Original feature support, module/route mapping and alpha01=alpha08 binding. Pool bounds/penalty, gamma box and selection gate are researcher settings, not newly calibrated expert knowledge.',
        frozen='RF, knowledge, references, memberships, priors, routes/weights, temperature, floor, ties. No forced Top1, posthoc reranking or new classifier.',
        stopping='No additional seed, budget, scale, target, group or boundary; test sealed, Word and formal baseline untouched.',
        source_hashes={str(p):io.sha(p) for p in sources()})
    io.dump(out/'protocol.json', protocol); io.dump(out/'protocol_hash.json',dict(sha256=io.sha(out/'protocol.json')))
    for p in [Path(__file__), ROOT/'BRB/sa16_pool_sensitivity.py', ROOT/'tests/test_sa16_pool_sensitivity.py']:
        shutil.copy2(p, out/p.name)
    print('PROTOCOL_FROZEN',out,flush=True)
    frame = load_train()
    assignment = pd.read_csv(io.FOLDS/'outer_assignments.csv')
    held = set(assignment[assignment.holdout_fold==OUTER].sample_id)
    fit = set(frame.index)-held
    inner = pd.read_csv(NESTED/f'outer{OUTER}'/'inner_assignments.csv')
    assert len(fit)==400 and len(held)==200 and set(inner.sample_id)==fit
    isolation=[]
    folders={j:NESTED/f'outer{OUTER}'/f'inner_model{j}' for j in range(3)}
    for j,folder in folders.items():
        fitted=set(io.readj(folder/'fit_ids.json')); h=set(io.readj(folder/'heldout_ids.json'))
        system=pd.read_csv(folder/'system_split.csv'); local=pd.read_csv(folder/'local_split.csv')
        assert fitted | h == fit and not fitted & h and not (fitted | h) & held
        assert h == set(inner[inner.fold==j].sample_id)
        assert set(system.sample_id)==fitted and set(local.sample_id)==fitted
        assert set(system.role)=={'fit','calibration'}
        for n,digest in io.readj(folder/'model_hashes.json').items():
            assert io.sha(folder/n)==digest
        isolation.append(dict(inner_fold=j, fit_ids=sorted(fitted), internal_holdout_ids=sorted(h),
            outer_holdout_ids=sorted(held), fit_outer_intersection=[], calibration_outer_intersection=[],
            references_outer_intersection=[], model_source=str(folder),
            provenance='Archived nested model, fit_ids/system_split/local_split/model_hashes checked; no refitting.'))
    io.dump(out/'isolation.json',isolation)
    io.dump(out/'split_ids.json',dict(outer_index=OUTER,search_pool=sorted(fit),holdout=sorted(held)))
    cache=build_cache(frame.loc[sorted(fit)],inner,folders,np.array(cfg['x0']),out,'inner')
    assert len(cache['rows'])==320
    # Reproduce archived original-model OOF outputs, aligned by ID.
    archive=NESTED/f'outer{OUTER}'/'inner_cache'
    old=dict(np.load(archive/'cache.npz')); oldrows=io.jl(archive/'rows.jsonl')
    from BRB.sa16_ch4 import batch_predict
    temps={int(k):v for k,v in io.readj(archive/'temperatures.json').items()}
    op=np.zeros((320,16))
    for j in range(3):
        ix=np.flatnonzero(old['fold']==j)
        op[ix]=batch_predict(old['evidence'][ix],old['weights'][ix],cfg['x0'],temps[j])[0]
    lookup={r['sample_id']:op[i] for i,r in enumerate(oldrows)}
    p,_=predict(cache,np.array(cfg['x0']),[0]*3)
    np.testing.assert_allclose(p,[lookup[r['sample_id']] for r in cache['rows']],atol=1e-12,rtol=0)
    base=evaluate(cache,initial_coordinates(cfg['x0']),cfg)
    io.dump(out/'inner_initial.json',base)
    io.dump(out/'training_hashes.json',{n:io.sha(out/n) for n in ['inner.npz','inner_rows.jsonl','inner_temperatures.json','split_ids.json','isolation.json']})
    print('PREPARED',out,base['Top1_hits'],base['Top3_hits'],flush=True)


def train(out):
    protocol=verify_sources(out);cfg=protocol['source_config'];cache=read_cache(out)
    for n,h in io.readj(out/'training_hashes.json').items(): assert io.sha(out/n)==h
    base=io.readj(out/'inner_initial.json');wins=[]
    for seed in cfg['seeds']:
        folder=out/'runs'/str(seed);folder.mkdir(parents=True,exist_ok=False)
        es=cma.CMAEvolutionStrategy(initial_coordinates(cfg['x0']),cfg['sigma0'],dict(seed=seed,popsize=12,
            CMA_stds=protocol['sampling']['CMA_stds'],CMA_diagonal=cfg['CMA_diagonal'],verbose=-9,verb_disp=0,verb_log=0,maxiter=80))
        np.testing.assert_allclose(es.stds,protocol['sampling']['expected_marginal'],atol=1e-12,rtol=0)
        io.dump(folder/'initial_scale.json',dict(sigma=es.sigma,actual_marginal_std=np.asarray(es.stds).tolist()))
        records=[];updates=[];best=None
        def calc(z,gen):
            nonlocal best
            r=dict(seed=seed,evaluation=len(records),generation=gen,raw_coordinates=np.asarray(z).tolist(),**evaluate(cache,z,cfg,base))
            r['projected']=bool(np.any(np.asarray(z)!=r['projected_coordinates']))
            r['pool_projected']=bool(np.any(np.asarray(z)[:3]!=r['rho']))
            r['gamma_projected']=bool(np.any(np.asarray(z)[3:]!=np.array(r['theta'])[16:]))
            if best is None or comparison_key(r)<comparison_key(best):best=dict(r)
            r.update(selected_evaluation=best['evaluation'],selected_objective=best['objective'])
            records.append(r);return r
        calc(initial_coordinates(cfg['x0']),0)
        for gen in range(1,81):
            zs=es.ask();batch=[calc(z,gen) for z in zs]
            order=sorted(range(12),key=lambda i:comparison_key(batch[i]));ranks=[0]*12
            for rank,i in enumerate(order):ranks[i]=rank
            for r,rank in zip(batch,ranks):r['solver_rank']=rank
            before=es.mean.copy();sigma=es.sigma;es.tell(zs,ranks)
            updates.append(dict(generation=gen,raw_tell=[np.asarray(z).tolist() for z in zs],solver_ranks=ranks,
                mean_before=before.tolist(),mean_after=es.mean.tolist(),sigma_before=float(sigma),sigma_after=float(es.sigma),
                feasible_count=sum(r['feasible'] for r in batch),min_sampled_objective=min(r['objective'] for r in batch),
                selected_objective=best['objective'],selected_evaluation=best['evaluation'],initial_objective=base['objective']))
        assert len(records)==961 and best['feasible'] and (best['evaluation']==0 or best['objective']<base['objective'])
        best.update(projection_rate=sum(r['projected'] for r in records[1:])/960,
                    gamma_projection_rate=sum(r['gamma_projected'] for r in records[1:])/960,
                    pool_projection_rate=sum(r['pool_projected'] for r in records[1:])/960)
        io.jsonl(folder/'candidates.jsonl',records);io.jsonl(folder/'search_updates.jsonl',updates)
        io.dump(folder/'selected.json',best);io.dump(folder/'stop.json',dict(new_candidates=960,reason='frozen_budget'))
        wins.append(best)
        print('SEARCH_DONE',seed,best['evaluation'],best['Top1_hits'],best['Top3_hits'],flush=True)
    winner=min(wins,key=lambda r:(r['objective'],r['seed']))
    io.dump(out/'selection_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),selected_seed=winner['seed'],
        holdout_evaluated=False,development_read=False,
        parameters={str(p.relative_to(out)):io.sha(p) for p in sorted((out/'runs').glob('*/selected.json'))}))
    print('FROZEN',winner['seed'],flush=True)


def replay(cache,frame,folders,theta,rho,out,name):
    p,local=predict(cache,theta,rho)
    met,pred,_=sample_metrics(p,cache['truth'],cache['rows'],local)
    full=[];checks=[];runtimes={}
    for j,folder in folders.items():
        forest,up,sel=model(folder)
        runtimes[j]=PowerPoolRuntime(forest,up,sel,theta,rho)
    for i,row in enumerate(cache['rows']):
        r=runtimes[row['fold']].predict(observation(frame.loc[row['sample_id']].to_dict()),True)
        error=max(abs(r['scores'][m]-p[i,k]) for k,m in enumerate(io.MODULE_IDS))
        assert error<1e-12 and r['ranking']==pred[i]['ranking']
        np.testing.assert_allclose([r['trace']['effective_weights'].get(s,0) for s in io.ROUTES],cache['weights'][i],atol=1e-12,rtol=0)
        full.append(dict(**row,**r));checks.append(dict(sample_id=row['sample_id'],error=error,ranking_equal=True,weights_equal=True))
    io.jsonl(out/(name+'_full.jsonl'),full);io.jsonl(out/(name+'_predictions.jsonl'),pred)
    io.csv(out/(name+'_entry_checks.csv'),checks)
    return met,pred


def finish(out):
    global DEV_ALLOWED
    protocol=verify_sources(out);cfg=protocol['source_config'];center=np.array(cfg['x0'])
    freeze=io.readj(out/'selection_freeze.json')
    for n,h in freeze['parameters'].items():assert io.sha(out/n)==h
    assert not (out/'completed.json').exists()
    frame=load_train();split=io.readj(out/'split_ids.json')
    inner=read_cache(out)
    assignment=pd.DataFrame(dict(sample_id=split['holdout'],fold=OUTER))
    hold=build_cache(frame.loc[split['holdout']],assignment,{OUTER:io.FOLDS/f'fold{OUTER}'},center,out,'holdout')
    assert len(hold['rows'])==160
    wins=[io.readj(out/'runs'/str(s)/'selected.json') for s in cfg['seeds']]
    specs=[('Baseline',0,center,np.zeros(3))]+[('PoolSensitivity',r['seed'],np.array(r['theta']),np.array(r['rho'])) for r in wins]
    metrics=[];pairs=[];folds=[]
    for scope,cache,folders in [('InnerOOF',inner,{j:NESTED/f'outer{OUTER}'/f'inner_model{j}' for j in range(3)}),
                                ('TrainingHoldout',hold,{OUTER:io.FOLDS/f'fold{OUTER}'})]:
        for group,seed,theta,rho in specs:
            met,pred=replay(cache,frame,folders,theta,rho,out,f'{scope}_{group}_{seed}')
            metrics.append(dict(scope=scope,group=group,seed=seed,selected=seed==0 or seed==freeze['selected_seed'],**met))
            if seed==0:basepred=pred
            else:pairs+=io.pair_rows(basepred,pred,scope,'PoolSensitivity_vs_Baseline',seed)
            if scope=='InnerOOF':
                p,local=predict(cache,theta,rho)
                for f in range(3):
                    ix=np.flatnonzero(cache['fold']==f)
                    fm,_,_=sample_metrics(p[ix],cache['truth'][ix],[cache['rows'][i] for i in ix],local[ix])
                    folds.append(dict(group=group,seed=seed,fold=f,**fm))
    hb=next(r for r in metrics if r['scope']=='TrainingHoldout' and r['seed']==0)
    hr=[r for r in metrics if r['scope']=='TrainingHoldout' and r['seed']!=0]
    gate=advancement(hb,hr,freeze['selected_seed'])
    io.dump(out/'holdout_gate.json',dict(utc=datetime.now(timezone.utc).isoformat(),baseline=hb,runs=hr,**gate))
    print('HOLDOUT_GATE',gate,flush=True)
    if gate['passed']:
        DEV_ALLOWED=True
        dev=pd.read_csv(io.DATA/'validation_manifest.csv').merge(pd.read_csv(io.OLD/'features_validation.csv',float_precision='round_trip'),on='sample_id',validate='one_to_one')
        dev=dev[dev.fault_module_id.isin(io.MODULE_IDS)].set_index('sample_id',drop=False)
        assert len(dev)==240 and dev.index.is_unique
        # Preserve the selected 400-training-sample parameter fit; no second search.
        folder=out/'development_model';folder.mkdir()
        io.dump(folder/'upstream.json',cfg['frozen_upstream']);io.dump(folder/'selected.json',cfg['frozen_selected'])
        shutil.copy2(io.OLD/'models/rf.pkl',folder/'rf.pkl')
        dc=build_cache(dev,pd.DataFrame(dict(sample_id=dev.index,fold=0)),{0:folder},center,out,'development')
        for group,seed,theta,rho in specs:
            met,pred=replay(dc,dev,{0:folder},theta,rho,out,f'development_{group}_{seed}')
            metrics.append(dict(scope='Development',group=group,seed=seed,selected=seed==0 or seed==freeze['selected_seed'],**met))
            if seed==0:
                assert (met['Top1_hits'],met['Top3_hits'])==(155,200)
                basepred=pred
            else:pairs+=io.pair_rows(basepred,pred,'Development','PoolSensitivity_vs_Baseline',seed)
    io.csv(out/'performance.csv',metrics);io.csv(out/'inner_fold_metrics.csv',folds);group_pairs(out,pairs)
    io.dump(out/'completed.json',dict(new_candidates=2880,selected_seed=freeze['selected_seed'],
        development_evaluated=gate['passed'],holdout_gate=gate,extra_search=False,test_read=False,baseline_replaced=False))
    verify_sources(out)
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','finish']);parser.add_argument('--out',type=Path)
    args=parser.parse_args();sys.addaudithook(guard)
    if args.stage=='prepare':prepare()
    elif args.stage=='train':train(args.out)
    else:finish(args.out)
