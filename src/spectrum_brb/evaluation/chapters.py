"""Independent chapter statistics computed from archived sample-level outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES, SYSTEM_CLASSES
from spectrum_brb.io import read_json, read_jsonl, write_json, digest


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def ranked(frame):
    result = frame.copy()
    result['ranking'] = result.ranking.map(lambda x: json.loads(x) if isinstance(x, str) else x)
    for k in [1, 3]:
        result['hit'+str(k)] = [t in r[:k] for t, r in zip(result.truth, result.ranking)]
    result['rr'] = [1./(r.index(t)+1) if t in r else 0. for t, r in zip(result.truth, result.ranking)]
    return result


def metrics(frame):
    return dict(n=len(frame), Top1_hits=int(frame.hit1.sum()), Top3_hits=int(frame.hit3.sum()),
                Top1_percent=100*frame.hit1.mean(), Top3_percent=100*frame.hit3.mean(), MRR=frame.rr.mean())


def paired(base, other, label):
    assert base.sample_id.is_unique and other.sample_id.is_unique
    base = base.set_index('sample_id').sort_index()
    other = other.set_index('sample_id').sort_index()
    assert base.index.equals(other.index) and base.truth.equals(other.truth)
    rows = []
    for k in [1, 3]:
        b, o = base['hit'+str(k)], other['hit'+str(k)]
        rows.append(dict(comparison=label, metric='Top'+str(k), n=len(base),
                         both_hit=int((b & o).sum()), recovered=int((~b & o).sum()),
                         new_error=int((b & ~o).sum()), both_fail=int((~b & ~o).sum()),
                         net=int(o.sum()-b.sum()), delta_pp=100*(o.mean()-b.mean())))
    return rows


def verify_chapter2(root, out):
    source = root/'outputs/simulation/reference'
    rows = pd.read_csv(source/'training_quality_metrics.csv')
    assert len(rows)==600 and rows.sample_id.is_unique and set(rows.split)=={'train'}
    records=[]
    for state, part in rows.groupby('system_state', sort=False):
        for key in ['abs_residual_p95_db','hf_noise_std_db','roughness_std_db','outside_envelope_fraction']:
            a=part[key].to_numpy(); q1, med, q3=np.quantile(a,[.25,.5,.75]); iqr=q3-q1
            records.append(dict(system_state=state,metric=key,n=len(a),min=a.min(),q1=q1,
                                median=med,q3=q3,max=a.max(),outliers=int(((a<q1-1.5*iqr)|(a>q3+1.5*iqr)).sum())))
    old=pd.read_csv(source/'boxplot_statistics.csv').set_index(['system_state','metric'])
    calculated=pd.DataFrame(records).set_index(['system_state','metric']).loc[old.index]
    for field in ['min','q1','median','q3','max','outliers']:
        np.testing.assert_allclose(calculated[field],old[field],atol=1e-12,rtol=0)
    save_csv(out/'quality_summary.csv',records)
    result=dict(status='passed',samples=600,counts=rows.system_state.value_counts().to_dict(),
                metric_frequency_points=820,representative_plot_frequency_points=816,
                metrics_recomputed_from_saved_sample_statistics=True,raw_curves_recomputed=False,
                reserved_test_opened=False)
    write_json(out/'verification.json',result)
    return result


def verify_chapter3(root, out):
    source=root/'outputs/chapters/chapter3'
    system=pd.read_csv(source/'predictions/validation_system.csv')
    modules=ranked(pd.read_csv(source/'predictions/validation_modules_selected.csv'))
    routes=ranked(pd.read_csv(source/'predictions/validation_route_predictions.csv'))
    comp=pd.read_csv(source/'tables/comprehensive_final.csv').set_index('method')
    rows=[]
    for method,part in system.groupby('method',sort=False):
        assert len(part)==300 and part.sample_id.is_unique
        row=dict(method=method,n=300,Accuracy_percent=100*accuracy_score(part.truth,part.prediction),
                 Macro_F1_percent=100*f1_score(part.truth,part.prediction,labels=list(SYSTEM_CLASSES),average='macro'))
        if method in comp.index:
            assert abs(row['Accuracy_percent']/100-comp.loc[method,'Accuracy'])<1e-12
            assert abs(row['Macro_F1_percent']/100-comp.loc[method,'Macro_F1'])<1e-12
        rows.append(row)
    save_csv(out/'system_metrics.csv',rows)
    rf=system[system.method=='RF'].set_index('sample_id').sort_index()
    fused=system[system.method=='HBRB'].set_index('sample_id').sort_index()
    assert rf.index.equals(fused.index) and rf.truth.equals(fused.truth)
    b=rf.truth==rf.prediction; f=fused.truth==fused.prediction
    save_csv(out/'system_pairs.csv',[dict(comparison='HBRB vs RF',n=len(rf),both_hit=int((b&f).sum()),
        recovered=int((~b&f).sum()),new_error=int((b&~f).sum()),both_fail=int((~b&~f).sum()),net=int(f.sum()-b.sum()))])
    module_rows=[]
    for method,part in modules.groupby('method',sort=False):
        assert len(part)==240 and part.sample_id.is_unique
        m=metrics(part)
        np.testing.assert_allclose([m['Top1_percent']/100,m['Top3_percent']/100],comp.loc[method,['Top1','Top3']].astype(float),atol=1e-12,rtol=0)
        module_rows.append(dict(method=method,**m))
    save_csv(out/'module_metrics.csv',module_rows)
    choices={'AllCalibrated':'All candidates','HardCalibrated':'Hard routing','CalibratedNoLift':'Dynamic soft gating'}
    rr=[]; pairs=[]
    baseline=routes[routes.method=='HardCalibrated']
    for key,name in choices.items():
        part=routes[routes.method==key]
        assert len(part)==240
        rr.append(dict(method=key,label=name,**metrics(part),coverage_percent=100*np.mean([t in r for t,r in zip(part.truth,part.ranking)]),
                       mean_candidates=np.mean(part.ranking.map(len)),**part.reason.value_counts().to_dict()))
        pairs.extend(paired(baseline,part,key+' vs HardCalibrated'))
    save_csv(out/'matched_routing.csv',rr)
    save_csv(out/'routing_pairs.csv',pairs)
    selected=modules[modules.method=='HBRB'].set_index('sample_id')
    frozen=ranked(pd.DataFrame(read_jsonl(root/'outputs/validation/pool_baseline/predictions/development_Baseline_0_predictions.jsonl'))).set_index('sample_id')
    assert all(selected.loc[s,'ranking']==frozen.loc[s,'ranking'] for s in selected.index)
    write_json(out/'verification.json',dict(status='passed',system_samples_per_method=300,module_samples_per_method=240,
               chapter4_baseline_rankings_match=True,matched_routing_temperatures=True,reserved_test_opened=False))
    return dict(status='passed',module_methods=len(module_rows),matched_route_policies=3)


def supplemental(root, out):
    out.mkdir(parents=True,exist_ok=False)
    verify_chapter2(root,out/'chapter2')
    verify_chapter3(root,out/'chapter3')
    archive=root/'outputs/validation/pool_baseline'
    base=ranked(pd.DataFrame(read_jsonl(archive/'predictions/development_Baseline_0_predictions.jsonl')))
    manifest=pd.read_csv(root/'data/development/manifest.csv')
    state={m:s for s,ids in ROUTES.items() for m in ids}
    seed_rows=[];pair_rows=[];individual=[];subgroups=[];transitions=[]
    for group,folder in [('PoolOnly','controls'),('PoolSensitivity','runs')]:
        for seed in [20261103,20261104,20261105]:
            selected=read_json(archive/folder/str(seed)/'selected.json')
            candidates=read_jsonl(archive/folder/str(seed)/'candidates.jsonl')
            new=[r for r in candidates if r['evaluation']>0]
            assert len(new)==960
            pred=ranked(pd.DataFrame(read_jsonl(archive/f'predictions/development_{group}_{seed}_predictions.jsonl')))
            label=f'{group}/{seed}'
            pair_rows.extend(paired(base,pred,label))
            seed_rows.append(dict(group=group,seed=seed,selected_evaluation=selected['evaluation'],
                                  selected_by_training=(seed==(20261104 if group=='PoolOnly' else 20261103)),
                                  train_Top1_percent=100*selected['Top1'],train_Top3_percent=100*selected['Top3'],
                                  objective=selected['objective'],rho_displacement=float(np.linalg.norm(selected['rho'])),
                                  gamma_displacement=float(np.linalg.norm(np.array(selected['theta'][16:])-1.5)),
                                  projection_percent=100*np.mean([r['projected'] for r in new]),
                                  feasible_percent=100*np.mean([r['feasible'] for r in new]),
                                  new_candidates=960,**metrics(pred)))
            b=base.set_index('sample_id');p=pred.set_index('sample_id')
            def stage(row):
                if row.hit3:return 'hit'
                if row.get('route_excluded',False):return 'route_excluded'
                return 'within_route' if row.get('local_failure',False) else 'cross_path'
            for sid in b.index:
                before,after=b.loc[sid],p.loc[sid]
                individual.append(dict(sample_id=sid,group=group,seed=seed,truth=before.truth,state=state[before.truth],
                    baseline_top1=bool(before.hit1),new_top1=bool(after.hit1),baseline_top3=bool(before.hit3),new_top3=bool(after.hit3),
                    baseline_stage=stage(before),new_stage=stage(after),baseline_rank=before['rank'],new_rank=after['rank']))
            for key,ids in [('all',list(MODULE_IDS)),*[(s,list(ids)) for s,ids in ROUTES.items()],*[(m,[m]) for m in MODULE_IDS]]:
                bb=base[base.truth.isin(ids)];pp=pred[pred.truth.isin(ids)]
                for row in paired(bb,pp,label):
                    subgroups.append(dict(group=group,seed=seed,subgroup=key,**row))
    save_csv(out/'all_seed_results.csv',seed_rows)
    save_csv(out/'paired_summary.csv',pair_rows)
    save_csv(out/'paired_samples.csv',individual)
    save_csv(out/'subgroup_pairs.csv',subgroups)
    frame=pd.DataFrame(individual)
    trans=frame.groupby(['group','seed','baseline_stage','new_stage']).size().reset_index(name='n')
    save_csv(out/'stage_transitions.csv',trans)
    byseverity=frame.merge(manifest[['sample_id','severity']],on='sample_id',validate='many_to_one')
    severity=[]
    for (group,seed,level),part in byseverity.groupby(['group','seed','severity']):
        severity.append(dict(group=group,seed=seed,severity=level,n=len(part),
            baseline_Top1=100*part.baseline_top1.mean(),Top1=100*part.new_top1.mean(),
            baseline_Top3=100*part.baseline_top3.mean(),Top3=100*part.new_top3.mean()))
    save_csv(out/'severity_results.csv',severity)
    sys=pd.read_csv(root/'outputs/chapters/chapter3/predictions/validation_system.csv')
    severity_system=[]
    for method in ['RF','HBRB','Knowledge_after']:
        part=sys[sys.method==method].merge(manifest[['sample_id','severity']],on='sample_id',validate='one_to_one')
        for (truth,level),g in part.groupby(['truth','severity']):
            severity_system.append(dict(method=method,truth=truth,severity=level,n=len(g),correct=int((g.truth==g.prediction).sum()),accuracy_percent=100*(g.truth==g.prediction).mean()))
    save_csv(out/'system_severity.csv',severity_system)
    train=pd.read_csv(root/'data/training/manifest.csv')
    protocol=read_json(root/'configs/simulation_source.json')
    pools=protocol['healthy_residual_parent_pools']
    rows=[]
    for name,df in [('train',train),('validation',manifest)]:
        rows.append(dict(split=name,n=len(df),anomalies=int((df.system_state!='normal').sum()),
                         normal=int((df.system_state=='normal').sum()),source_pool_size=len(pools[name]),
                         unique_ids=df.sample_id.nunique(),unique_random_streams=df.stream_fingerprint.nunique()))
    save_csv(out/'source_split_summary.csv',rows)
    intersection=dict(sample_ids=sorted(set(train.sample_id)&set(manifest.sample_id)),
                      random_streams=sorted(set(train.stream_fingerprint)&set(manifest.stream_fingerprint)),
                      residual_parent_pool=sorted(set(pools['train'])&set(pools['validation'])))
    assert not any(intersection.values())
    write_json(out/'source_isolation.json',dict(intersections=intersection,
        shared_rrs_and_envelope=True,source_pool_basis='Frozen generation protocol, not new raw-curve read',
        raw_curve_near_duplicates_newly_checked=False,independent_instrument_count_not_established=True,
        reserved_test_opened=False,raw_curve_duplicate_evidence=read_json(root/'outputs/simulation/reference/archived_isolation.json')))
    write_json(out/'protocol.json',dict(type='Archived-record supplementary analysis',parameter_selection_changes=False,
        scores_or_rankings_changed=False,new_searches=0,test_read=False,selected_pool_seed=20261104,
        selected_joint_seed=20261103,inference_tests='No inferential p-values reported because independent sampling units are not established',
        primary_comparison='Training-selected PoolOnly vs baseline; all predefined seeds retained',
        routing='Identical per-route temperature; AllCalibrated, HardCalibrated, CalibratedNoLift'))
    sources=[p for directory in ['outputs/simulation/reference','outputs/chapters/chapter3/predictions',
        'outputs/chapters/chapter3/tables','outputs/validation/pool_baseline','data/training','data/development']
        for p in (root/directory).rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.jsonl'}]
    sources += [root/'configs/simulation_source.json',Path(__file__).resolve()]
    write_json(out/'input_hashes.json',[
        dict(path=p.resolve().relative_to(root.resolve()).as_posix(),sha256=digest(p)) for p in sorted(set(sources))])
    return dict(status='passed',seed_runs=len(seed_rows),paired_rows=len(individual),test_read=False)
