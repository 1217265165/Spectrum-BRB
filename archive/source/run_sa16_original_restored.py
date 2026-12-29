"""Restore the original SA16 objective; supplement only missing OOF ablations."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import sys
import shutil
import pickle
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import cma
import tools.run_sa16_top3_objective as io
from tools.run_sa16_feasibility_pcma import load_cache
from BRB.sa16_ch4 import pack, expand, project, objective, scalar_predict
from BRB.sa16_ch4_runtime import SA16Chapter4Runtime

OUT = ROOT/'Output/sa16_original_restored_20261129'
ARCHIVE = ROOT/'Output/sa16_ch4_top3_20261104_113839'
GROUPS = ['Full', 'NoRank', 'NoReg', 'NoProj']


def coefficients(cfg, group):
    return cfg['coefficients'][dict(NoRank='w/o-Rank', NoReg='w/o-Reg', NoProj='w/o-Proj').get(group, 'Full')]


def original_objective(p, y, x, center, group, coef):
    return objective(p, y, x, center, **coef)


def search(cfg, cache, group, seed):
    dest = OUT/'runs'/f'{group}_{seed}'
    dest.mkdir(parents=True)
    center = np.array(cfg['x0'])
    es = cma.CMAEvolutionStrategy(pack(center), cfg['sigma0'], dict(
        seed=seed, popsize=cfg['population'], CMA_stds=cfg['CMA_stds'],
        CMA_diagonal=cfg['CMA_diagonal'], verbose=-9, verb_log=0,
        verb_disp=0, maxiter=cfg['generations']))
    records, updates = [], []
    best = None

    def evaluate(z, generation):
        nonlocal best
        raw = expand(z)
        x = raw.copy() if group == 'NoProj' else project(z)
        outside = (raw < .1) | (raw > 5.)
        r = dict(evaluation=len(records), generation=generation, raw=raw.tolist(), theta=x.tolist(),
                 raw_outside=bool(outside.any()), raw_outside_slots=int(outside.sum()),
                 projected=bool(group != 'NoProj' and outside.any()))
        try:
            r.update(objective(io.predict(cache, x), cache['truth'], x, center,
                               **coefficients(cfg, group)), status='OK', reason='')
            if best is None or r['objective'] < best['objective']:
                best = dict(r)
        except (ValueError, FloatingPointError, OverflowError) as error:
            r.update(status='INVALID', reason=str(error), objective=1e12)
        assert best is not None
        r.update(best_objective=best['objective'], selected_evaluation=best['evaluation'])
        records.append(r)
        return r['objective']

    evaluate(pack(center), 0)
    for generation in range(1, 81):
        before, sigma = es.mean.copy(), es.sigma
        zs = es.ask()
        scores = [evaluate(np.asarray(z), generation) for z in zs]
        es.tell(zs, scores)
        updates.append(dict(generation=generation, mean_before=before.tolist(), mean_after=es.mean.tolist(),
                            sigma_before=float(sigma), sigma_after=float(es.sigma),
                            raw_tell=[np.asarray(z).tolist() for z in zs], fitness=scores))
    assert len(records) == 961
    io.jsonl(dest/'candidates.jsonl', records)
    io.jsonl(dest/'search_updates.jsonl', updates)
    io.dump(dest/'selected.json', best)
    io.dump(dest/'best_sampled.json', min([r for r in records[1:] if r['status']=='OK'], key=lambda r:(r['objective'], r['evaluation'])))
    io.csv(dest/'history.csv', [{k:v for k,v in r.items() if k not in ['theta','raw']} for r in records])
    io.dump(dest/'stop.json', dict(reason='fixed_80_generation_budget', advisory={str(k):str(v) for k,v in es.stop().items()}))
    print('SEARCH_DONE', group, seed, best['evaluation'], best['Top1'], best['Top3'], best['objective'], flush=True)


def main():
    cfg = io.readj(ARCHIVE/'protocol.json')['source_config']
    center = np.array(cfg['x0'])
    assert cfg['generations']==80 and cfg['population']==12
    assert cfg['seeds']==[20261103,20261104,20261105]
    protocol = dict(source_config=cfg, groups=GROUPS, learning='480 abnormal joint training OOF; same frozen 3 folds',
        objective='1-BalAcc + .1 mean[max(0,.1+max_other-Ptrue)] + .05 sum16(alpha-1)^2 + .001 sum3(gamma-1.5)^2',
        ablations='NoRank: rank_mu=0; NoReg: alpha_lambda=gamma_lambda=0; NoProj: skip box only, finite positive domain retained',
        selection='minimum own OOF objective including initial; then evaluation index; across seeds objective then ascending seed',
        update='raw sampled 18 coordinates tell, fitness evaluated on projected/expanded 19 slots; no performance constraint',
        projection='[.1,5] elementwise; tied slots 0/7; no projection in NoProj',
        budget='Full: reuse 3 Original runs; NoRank/NoReg/NoProj: 9 new runs, 960 new each + initial',
        regularizer='sum over 19 stored slots, bound prior counted twice; displacement same 19-slot L2',
        invalid='positive finite only, invalid candidate fitness 1e12, counted, no resampling',
        validation='all group/seed parameters frozen before validation; no validation model selection',
        test_access=False, method_changed=False)
    io.dump(OUT/'protocol.json', protocol)
    io.dump(OUT/'protocol_hash.json', dict(sha256=io.sha(OUT/'protocol.json')))
    files = [Path(__file__), io.FROZEN, ARCHIVE/'protocol.json', ARCHIVE/'oof_evidence_cache.npz',
             ARCHIVE/'fold_temperatures.json', ARCHIVE/'oof_index.csv', io.SOURCE/'joint_oof_all600.jsonl', io.SOURCE/'outer_assignments.csv']
    files += list((ROOT/'BRB').rglob('*.py'))
    for f in range(3):
        files += [io.SOURCE/f'fold{f}'/n for n in ['rf.pkl','upstream.json','selected.json','model_hashes.json']]
    hashes = {str(p):io.sha(p) for p in files}
    historical = io.readj(ARCHIVE/'input_hashes.json')
    for p,h in hashes.items():
        if p in historical:
            assert h == historical[p], p
    io.dump(OUT/'input_hashes.json', hashes)
    cache, baseline = load_cache()
    np.testing.assert_allclose(io.predict(cache, center), baseline, rtol=0, atol=1e-12)
    m = objective(baseline, cache['truth'], center, center)
    assert round(m['Top1']*480)==278 and round(m['Top3']*480)==395
    # Audit every independent coordinate against the unchanged scalar chain on all OOF records.
    checks=[]
    for coordinate in range(18):
        z=pack(center); z[coordinate]*=1.01; x=expand(z); batch=io.predict(cache,x)
        max_error=0.
        for i,r in enumerate(cache['rows']):
            _,result=scalar_predict(r['system_probabilities'],dict(zip(io.MODULE_IDS,cache['evidence'][i])),x,cache['temperatures'][r['fold']])
            error=max(abs(result['after_adjustment'][mid]-batch[i,j]) for j,mid in enumerate(io.MODULE_IDS))
            max_error=max(max_error,error)
            assert result['active_routes']==r['trace']['active_routes']
            assert result['effective_weights']==r['trace']['effective_weights']
        assert max_error<1e-12
        checks.append(dict(coordinate=coordinate,max_scalar_error=max_error,changed_samples=int((np.abs(batch-baseline).max(axis=1)>1e-14).sum())))
    io.csv(OUT/'coordinate_injection_checks.csv',checks)
    reuse=[]
    for seed in cfg['seeds']:
        src=ARCHIVE/'runs'/f'Original_{seed}';dest=OUT/'runs'/f'Full_{seed}'
        shutil.copytree(src,dest)
        records=io.jl(dest/'candidates.jsonl'); win=io.readj(dest/'selected.json')
        assert len(records)==961 and win['evaluation']==min(records,key=lambda r:(r['objective'],r['evaluation']))['evaluation']
        computed=objective(io.predict(cache,np.array(win['theta'])),cache['truth'],win['theta'],center)
        assert abs(computed['objective']-win['objective'])<1e-12
        reuse.append(dict(group='Full',seed=seed,source=str(src),candidate_hash=io.sha(src/'candidates.jsonl'),
                          prior_all_candidate_audit=str(ROOT/'Output/sa16_local_projection_20261106_142125/wide_protocol_match.json')))
    io.dump(OUT/'archive_reuse.json',reuse)
    print('PROTOCOL_FROZEN', OUT, flush=True)
    for group in GROUPS[1:]:
        for seed in cfg['seeds']:
            search(cfg,cache,group,seed)
    summaries=[]
    for group in GROUPS:
        for seed in cfg['seeds']:
            dest=OUT/'runs'/f'{group}_{seed}';records=io.jl(dest/'candidates.jsonl');win=io.readj(dest/'selected.json')
            p=io.predict(cache,np.array(win['theta']));metrics,preds,bins=io.sample_metrics(p,cache['truth'],cache['rows'])
            io.jsonl(dest/'oof_selected_predictions.jsonl',preds)
            summaries.append(dict(group=group,seed=seed,**{k:v for k,v in win.items() if k not in ['theta','raw']},
                projected_count=sum(r['projected'] for r in records[1:]),invalid_count=sum(r['status']!='OK' for r in records[1:]),
                new_candidates=960,reused=group=='Full',Top1_hits=metrics['Top1_hits'],Top3_hits=metrics['Top3_hits']))
    io.csv(OUT/'training_runs.csv',summaries)
    chosen={g:min([r for r in summaries if r['group']==g],key=lambda r:(r['objective'],r['seed']))['seed'] for g in GROUPS}
    frozen={str(p.relative_to(OUT)):io.sha(p) for p in (OUT/'runs').glob('*/selected.json')}
    io.dump(OUT/'all_selected_hashes.json',dict(parameters=frozen,selected_seed_per_group=chosen,validation_read=False))
    io.GROUPS=GROUPS;io.coefficients=coefficients;io.objective3=original_objective
    io.finish_validation(OUT,cfg,center,hashes,frozen,18*480)
    done=io.readj(OUT/'completed.json')
    done.update(runs=12,new_candidates=8640,reused_candidates=2880,total_evaluations=11532)
    io.dump(OUT/'completed.json',done)
    shutil.copy2(__file__,OUT/Path(__file__).name)


if __name__=='__main__':
    sys.addaudithook(io.guard)
    main()
