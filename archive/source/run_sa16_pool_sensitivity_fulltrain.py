"""Complete six-dimensional full-training learning with matched archived controls."""
from pathlib import Path
from datetime import datetime, timezone
import sys
import argparse
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import run_sa16_pool_sensitivity as six
from tools import run_sa16_power_pool as pool
from tools import run_sa16_rule_pcma as io
from tools.run_sa16_top3_objective import sample_metrics
from tools.run_sa16_rule_blend import group_pairs
from BRB.sa16_pool_sensitivity import initial_coordinates

PREFLIGHT=ROOT/'Output/sa16_pool_sensitivity_20261213_194500'
CONTROL=ROOT/'Output/sa16_power_pool_20261213_143904'


def prepare():
    out=ROOT/'Output'/('sa16_pool_sensitivity_fulltrain_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    previous=io.readj(PREFLIGHT/'protocol.json')
    gate=io.readj(PREFLIGHT/'holdout_gate.json')
    assert gate['passed'] and gate['selected_ok'] and gate['all_seed_average_ok']
    assert io.readj(PREFLIGHT/'verification.json')['nested_isolation_checked']
    cfg=io.readj(CONTROL/'protocol.json')['source_config']
    assert cfg==previous['source_config']
    sources=[Path(__file__),ROOT/'tools/run_sa16_pool_sensitivity.py',ROOT/'tools/run_sa16_power_pool.py',
        ROOT/'BRB/sa16_pool_sensitivity.py',ROOT/'BRB/sa16_power_pool.py',ROOT/'BRB/sa16_ch4.py',
        ROOT/'BRB/sa16_ch4_runtime.py',ROOT/'BRB/sa16_adapter.py',ROOT/'BRB/sa16_route_revision.py',
        ROOT/'BRB/sa16_response_score_dev.py',ROOT/'tools/run_sa16_rule_pcma.py',ROOT/'tools/run_sa16_top3_objective.py',
        ROOT/'tools/run_sa16_rule_blend.py',io.DATA/'train_manifest.csv',io.OLD/'features_train.csv',
        io.FOLDS/'outer_assignments.csv']
    sources += [PREFLIGHT/n for n in ['protocol.json','protocol_hash.json','holdout_gate.json','selection_freeze.json','verification.json']]
    sources += [CONTROL/n for n in ['protocol.json','selection_freeze.json','training_cache.npz','training_rows.jsonl','temperatures.json','isolation.json','initial_full_entry.jsonl']]
    for f in range(3):
        sources += [io.FOLDS/f'fold{f}'/n for n in ['rf.pkl','upstream.json','selected.json','model_hashes.json']]
        sources += [io.FOLDS/n for n in [f'inner_system_fold{f}.csv',f'inner_local_fold{f}.csv']]
    for seed in cfg['seeds']:
        sources += [CONTROL/'runs'/f'PoolOnly_{seed}'/n for n in ['selected.json','candidates.jsonl','search_updates.jsonl','initial_scale.json']]
    protocol=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),source_config=cfg,
        phase='New authorized continuation: full-training learning after previous fixed holdout passed. Previous protocol/result is not rewritten.',
        main='Six-dimensional rho[3],gamma[3]; all original priors fixed. Exactly previous six-dimensional scoring, objective, comparison and scales.',
        formula=previous['formula'],objective=previous['objective'],comparison=previous['comparison'],
        sampling=previous['sampling'],coordinates=previous['coordinates'],bounds=previous['bounds'],initial=previous['initial'],
        prerequisite=dict(source=str(PREFLIGHT),passed_gate=True,reused_without_new_holdout_evaluation=True,
            limitation='One previously studied fixed holdout, not a fresh independent test nor three-outer-fold validation.'),
        data='Full 600-sample training population, 480 abnormal joint OOF predictions from existing three isolated folds; all 480 enter every candidate evaluation.',
        matched_control='Three-coordinate PoolOnly archive: same 480 rows, reference models, theta center, joint objective including pooling penalty, dual feasibility, seeds, 80x12 budget and shared-coordinate marginal SD .1. New arm additionally learns gamma at original marginal SD .3.',
        selection='Initial included. Both OOF Top1>=278 and Top3>=395 feasible. Feasible min J; infeasible normalized sum deficit then J; evaluation order ties. Across seeds min inner J then seed; no development choice.',
        budget=dict(seeds=cfg['seeds'],generations=80,population=12,new_per_seed=960,new_runs=3,new_candidates=2880,
                    reused_control_runs=3,additional_variants=0),
        development='Freeze all six configurations and each arm selected seed, then once replay all on same 240 anomalies. Recomputed control must match archive, otherwise stop and report discrepancies.',
        integrity='Full-training cache reuses legal fold-fitted references, temperatures and upstream. No model fitting, no test access, no label/ID in online scorer.',
        caveat='Designed after earlier development outcomes; exploratory method development. Parameters selected only on OOF; this is not independent-test performance.',
        stop='One fixed completion phase; no new targets, boundaries, scales, seeds, or fallback parameter/arm choices after development.',
        source_hashes={str(p):io.sha(p) for p in sources})
    io.dump(out/'protocol.json',protocol);io.dump(out/'protocol_hash.json',dict(sha256=io.sha(out/'protocol.json')))
    for p in [Path(__file__),ROOT/'BRB/sa16_pool_sensitivity.py',ROOT/'tools/run_sa16_pool_sensitivity.py',ROOT/'tests/test_sa16_pool_sensitivity.py']:
        shutil.copy2(p,out/p.name)
    print('PROTOCOL_FROZEN',out,flush=True)
    cache=pool.cache_read(CONTROL)
    # The generic search uses the name inner for its OOF cache, now all 480 records.
    six.save_cache(out,'inner',cache)
    base=six.evaluate(cache,initial_coordinates(cfg['x0']),cfg)
    assert (base['Top1_hits'],base['Top3_hits'])==(278,395)
    io.dump(out/'inner_initial.json',base)
    p,_=six.predict(cache,np.array(cfg['x0']),np.zeros(3))
    archived=io.jl(CONTROL/'initial_full_entry.jsonl')
    lookup={r['sample_id']:r for r in archived}
    regression=[]
    for i,row in enumerate(cache['rows']):
        old=lookup[row['sample_id']]
        error=max(abs(p[i,j]-old['scores'][m]) for j,m in enumerate(io.MODULE_IDS))
        assert error<1e-12
        regression.append(dict(sample_id=row['sample_id'],max_score_error=error))
    io.csv(out/'initial_regression.csv',regression)
    shutil.copy2(CONTROL/'isolation.json',out/'isolation.json')
    allids=set(pd.read_csv(io.DATA/'train_manifest.csv').sample_id)
    assignment=pd.read_csv(io.FOLDS/'outer_assignments.csv')
    isolation=[]
    for f in range(3):
        held=set(assignment[assignment.holdout_fold==f].sample_id);fit=allids-held
        system=pd.read_csv(io.FOLDS/f'inner_system_fold{f}.csv');local=pd.read_csv(io.FOLDS/f'inner_local_fold{f}.csv')
        assert set(system.sample_id)==fit and set(local.sample_id)==fit and not fit & held
        assert set(r['sample_id'] for i,r in enumerate(cache['rows']) if cache['fold'][i]==f)<=held
        for n,h in io.readj(io.FOLDS/f'fold{f}'/'model_hashes.json').items():assert io.sha(io.FOLDS/f'fold{f}'/n)==h
        isolation.append(dict(fold=f,fit_ids=sorted(fit),holdout_ids=sorted(held),intersection=[],
            calibration_ids=system[system.role=='calibration'].sample_id.tolist(),model_source=str(io.FOLDS/f'fold{f}')))
    io.dump(out/'isolation_rechecked.json',isolation)
    checks=[]
    for seed in cfg['seeds']:
        folder=CONTROL/'runs'/f'PoolOnly_{seed}'
        records=io.jl(folder/'candidates.jsonl');selected=io.readj(folder/'selected.json')
        scale=io.readj(folder/'initial_scale.json')
        np.testing.assert_allclose(scale['actual_marginal_std'],protocol['sampling']['expected_marginal'][:3],atol=1e-12,rtol=0)
        assert min(records,key=io.compare_key)['evaluation']==selected['evaluation']
        ev=six.evaluate(cache,np.r_[selected['rho'],np.array(cfg['x0'])[16:]],cfg,base)
        assert abs(ev['objective']-selected['objective'])<1e-12
        assert (ev['Top1_hits'],ev['Top3_hits'])==(selected['Top1_hits'],selected['Top3_hits'])
        dest=out/'controls'/str(seed);dest.mkdir(parents=True)
        for name in ['selected.json','candidates.jsonl','search_updates.jsonl','initial_scale.json']:
            shutil.copy2(folder/name,dest/name)
        checks.append(dict(seed=seed,selected_evaluation=selected['evaluation'],objective_equal=True,shared_scale_equal=True,
            Top1_hits=ev['Top1_hits'],Top3_hits=ev['Top3_hits'],new_search=False))
    io.csv(out/'matched_control_check.csv',checks)
    io.dump(out/'training_hashes.json',{n:io.sha(out/n) for n in ['inner.npz','inner_rows.jsonl','inner_temperatures.json','isolation_rechecked.json']})
    print('PREPARED',out,flush=True)


def freeze(out):
    six.verify_sources(out)
    cfg=io.readj(out/'protocol.json')['source_config']
    main=io.readj(out/'selection_freeze.json')
    controls=[io.readj(out/'controls'/str(seed)/'selected.json') for seed in cfg['seeds']]
    selected=min(controls,key=lambda r:(r['objective'],r['seed']))['seed']
    archived=io.readj(CONTROL/'selection_freeze.json')['selected_seeds']['PoolOnly']
    assert selected==archived
    params={**main['parameters'],**{str(p.relative_to(out)):io.sha(p) for p in (out/'controls').glob('*/selected.json')}}
    io.dump(out/'all_selected_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),
        selected_seeds=dict(PoolOnly=selected,PoolSensitivity=main['selected_seed']),parameters=params,development_read=False))


def finish(out):
    protocol=six.verify_sources(out);cfg=protocol['source_config'];center=np.array(cfg['x0'])
    frozen=io.readj(out/'all_selected_freeze.json')
    for n,h in frozen['parameters'].items():assert io.sha(out/n)==h
    assert not (out/'completed.json').exists()
    specs=[('Baseline',0,center,np.zeros(3),True)]
    for group,folder in [('PoolOnly','controls'),('PoolSensitivity','runs')]:
        for seed in cfg['seeds']:
            r=io.readj(out/folder/str(seed)/'selected.json')
            specs.append((group,seed,np.array(r['theta']),np.array(r['rho']),seed==frozen['selected_seeds'][group]))
    cache=six.read_cache(out);frame=six.load_train();metrics=[];pairs=[];folds=[]
    training_preds={}
    for group,seed,theta,rho,selected in specs:
        met,pred=six.replay(cache,frame,{f:io.FOLDS/f'fold{f}' for f in range(3)},theta,rho,out,f'TrainingOOF_{group}_{seed}')
        training_preds[(group,seed)]=pred
        metrics.append(dict(scope='TrainingOOF',group=group,seed=seed,selected=selected,**met))
        if seed:
            pairs+=io.pair_rows(training_preds[('Baseline',0)],pred,'TrainingOOF',group+'_vs_Baseline',seed)
        p,local=six.predict(cache,theta,rho)
        for f in range(3):
            ix=np.flatnonzero(cache['fold']==f)
            fm,_,_=sample_metrics(p[ix],cache['truth'][ix],[cache['rows'][i] for i in ix],local[ix])
            folds.append(dict(group=group,seed=seed,selected=selected,fold=f,**fm))
    pairs+=io.pair_rows(training_preds[('PoolOnly',frozen['selected_seeds']['PoolOnly'])],
        training_preds[('PoolSensitivity',frozen['selected_seeds']['PoolSensitivity'])],
        'TrainingOOF','PoolSensitivity_vs_PoolOnly',frozen['selected_seeds']['PoolSensitivity'])
    six.DEV_ALLOWED=True
    dev=pd.read_csv(io.DATA/'validation_manifest.csv').merge(pd.read_csv(io.OLD/'features_validation.csv',float_precision='round_trip'),on='sample_id',validate='one_to_one')
    dev=dev[dev.fault_module_id.isin(io.MODULE_IDS)].set_index('sample_id',drop=False)
    assert len(dev)==240 and dev.index.is_unique
    folder=out/'development_model';folder.mkdir()
    io.dump(folder/'upstream.json',cfg['frozen_upstream']);io.dump(folder/'selected.json',cfg['frozen_selected'])
    shutil.copy2(io.OLD/'models/rf.pkl',folder/'rf.pkl')
    dc=six.build_cache(dev,pd.DataFrame(dict(sample_id=dev.index,fold=0)),{0:folder},center,out,'development')
    devpreds={};reused_checks=[]
    for group,seed,theta,rho,selected in specs:
        met,pred=six.replay(dc,dev,{0:folder},theta,rho,out,f'development_{group}_{seed}')
        devpreds[(group,seed)]=pred
        metrics.append(dict(scope='Development',group=group,seed=seed,selected=selected,**met))
        if seed:
            pairs+=io.pair_rows(devpreds[('Baseline',0)],pred,'Development',group+'_vs_Baseline',seed)
        else:assert (met['Top1_hits'],met['Top3_hits'])==(155,200)
        if group=='PoolOnly':
            old=io.jl(CONTROL/f'development_PoolOnly_{seed}_predictions.jsonl')
            lookup={r['sample_id']:r for r in old}
            for r in pred:
                a=lookup[r['sample_id']]
                assert a['ranking']==r['ranking'] and a['Top1']==r['Top1'] and a['Top3']==r['Top3']
                np.testing.assert_allclose(a['probabilities'],r['probabilities'],atol=1e-12,rtol=0)
            reused_checks.append(dict(seed=seed,samples=240,rankings_equal=True,scores_equal=True,Top1_hits=met['Top1_hits'],Top3_hits=met['Top3_hits']))
    pairs+=io.pair_rows(devpreds[('PoolOnly',frozen['selected_seeds']['PoolOnly'])],
        devpreds[('PoolSensitivity',frozen['selected_seeds']['PoolSensitivity'])],
        'Development','PoolSensitivity_vs_PoolOnly',frozen['selected_seeds']['PoolSensitivity'])
    io.csv(out/'performance.csv',metrics);io.csv(out/'fold_metrics.csv',folds)
    io.csv(out/'control_development_replay.csv',reused_checks);group_pairs(out,pairs)
    chosen=next(r for r in metrics if r['scope']=='Development' and r['group']=='PoolSensitivity' and r['selected'])
    io.dump(out/'completed.json',dict(new_candidates=2880,new_runs=3,reused_runs=3,primary=chosen,
        basic_gain=chosen['Top1_hits']>=155 and chosen['Top3_hits']>200,
        challenge_pass=chosen['Top1_hits']>=155 and chosen['Top3_hits']>=217,
        test_read=False,development_evaluations=1,baseline_replaced=False,extra_variants=False))
    six.verify_sources(out)
    print('COMPLETE',chosen,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','finish']);parser.add_argument('--out',type=Path)
    args=parser.parse_args();sys.addaudithook(six.guard)
    if args.stage=='prepare':prepare()
    elif args.stage=='train':six.train(args.out);freeze(args.out)
    else:finish(args.out)
