"""Generate frozen SA16-934 simulation evidence only; no diagnostic model imports."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import shutil
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipelines.simulate.sa16_protocol import context, draw_parameters, generate_kernel, constrain, metrics
from pipelines.run_sa16_development import csvwrite, dump, sha

SOURCE = ROOT/'Output/sa16_route934_20261026_211651_final/sa16_protocol_config_934.json'
SPLITS = ('train', 'validation', 'test')
SEVERITIES = ('light', 'mid', 'severe')
EXPECTED = {'amp_error': [2,3,7,11,12,13,14,15,16], 'freq_error': [4,5,6], 'ref_error': [1,8,9,10]}


def check_routes(cfg):
    for state, numbers in EXPECTED.items():
        actual = [m['fault_module_id'] for m in cfg['modules'] if m['system_state'] == state]
        if actual != [f'SA16_{n:02d}' for n in numbers]:
            raise ValueError('STOP_ROUTE_MISMATCH: '+state)
    if len(cfg['modules']) != 16 or any(m['candidate_subnet'] != m['system_state'] for m in cfg['modules']):
        raise ValueError('STOP_ROUTE_OR_CANDIDATE_MISMATCH')


def stream_key(parent, module, severity, replicate, attempt):
    return [int(parent), int(module), int(severity), int(replicate), int(attempt)]


def freeze(out):
    cfg = json.loads(SOURCE.read_text(encoding='utf-8'))
    check_routes(cfg)
    kernel = ROOT/'pipelines/simulate/sa16_protocol.py'
    if sha(kernel) != cfg['source_hashes'][str(kernel)]:
        raise ValueError('STOP_KERNEL_CHANGED_SINCE_APPROVED_REVIEW')
    seeds = dict(zip(SPLITS, cfg['reserved_formal_seeds'][:3]))
    pool_seed = cfg['reserved_formal_seeds'][3]
    permutation = np.random.default_rng(pool_seed).permutation(64).tolist()
    pools = dict(zip(SPLITS, [permutation[:32], permutation[32:48], permutation[48:]]))
    cfg['parent_protocol_version'] = cfg['protocol_version']
    cfg['protocol_version'] = 'sa16_formal_934_v1'
    cfg['purpose'] = 'formal_parameterized_simulation_not_real_device_validation'
    cfg.pop('per_severity'); cfg.pop('normal_count')
    cfg['split_seeds'] = seeds
    cfg['healthy_pool_assignment_seed'] = pool_seed
    cfg['healthy_residual_parent_pools'] = pools
    cfg['per_module_severity_quota'] = dict(zip(SPLITS, [10,5,5]))
    cfg['normal_quota'] = dict(zip(SPLITS, [120,60,60]))
    cfg['random_stream_schema'] = '[split_parent_seed, hardware_number_or_0, severity_number_or_0, replicate_1based, attempt_1based]'
    cfg['ambiguity_groups'] = {'AMB_REF_01': ['SA16_01','SA16_08']}
    cfg['representative_selection'] = 'train only; minimum RMS distance to pointwise median final response; ties by sample_id'
    cfg['overlap_policy'] = {'exact_tolerance_db': 1e-10, 'shape_distance_threshold': .05,
        'shape_definition': 'median RMS distance between severity-specific mean unit-RMS kernel residuals',
        'matrix_scope': 'train only; all splits checked separately without selecting rules'}
    cfg['normalization'] = 'No fitted model normalization. Report statistics use train only. RRS/envelope are frozen external calibration, shared across splits.'
    cfg['evaluation_policy'] = {'top_k':[1,2,3], 'mrr':'1/rank over full 16-ID ranking; exclude normal',
        'tie_break':'descending posterior, then ascending stable SA16 ID; never use truth',
        'module_support':'all 16, test 15 each',
        'path_coverage':'abnormal samples whose true candidate_subnet is activated / all abnormal samples',
        'mean_candidate_count':'deduplicated physical module IDs, report abnormal and all samples separately',
        'routing_exclusion':'true fault_module_id absent from activated candidate set',
        'within_candidate_ranking_error':'true ID in candidate set but absent from Top-k; report for each k',
        'ambiguity_coverage':'on AMB_REF_01 truths: report any-member and all-members inclusion separately for candidate set and Top-k',
        'no_reranking':'ambiguity map is reporting-only; no truth-based reordering'}
    cfg['system_class_weight_formula'] = 'N_train/(4*n_train_class); only train counts'
    cfg['failure_policy'] = 'retry <=200; no generic fallback; any quota deficit stops whole job'
    cfg['common_valid_domain'] = 'all stored 820 points; response metrics/shape use [2:-2], inherited warp endpoint exclusion'
    for m in cfg['modules']:
        m['generation_status'] = 'FROZEN_FOR_FORMAL_GENERATION'
    files = [SOURCE, ROOT/'Output/baseline_artifacts.npz', kernel, Path(__file__),
             ROOT/'pipelines/run_sa16_development.py', ROOT/'tools/build_sa16_formal_evidence.py',
             ROOT/'baseline/baseline.py', ROOT/'pipelines/run_babeline.py']
    files += sorted(p for p in (ROOT/'normal_response_data').rglob('*') if p.is_file())
    cfg['input_code_hashes'] = {str(p):sha(p) for p in files}
    cfg['runtime'] = {'python':platform.python_version(),'numpy':np.__version__}
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'frozen_protocol.json', cfg)
    digest = sha(out/'frozen_protocol.json')
    (out/'frozen_protocol.sha256').write_text(digest+'  frozen_protocol.json\n', encoding='ascii')
    (out/'source_snapshot').mkdir()
    for p in files[:8]:
        if p.suffix == '.py':
            shutil.copy2(p, out/'source_snapshot'/p.name)
    dump(out/'generation_status.json', {'status':'FROZEN_BEFORE_GENERATION','protocol_sha256':digest})
    return cfg, digest


def sample(m, c, residuals, cfg, split, severity, replicate, attempt):
    module_no = int(m['fault_module_id'][-2:]) if m else 0
    level = SEVERITIES.index(severity)+1 if m else 0
    key = stream_key(cfg['split_seeds'][split], module_no, level, replicate, attempt)
    sequence = np.random.SeedSequence(key)
    fingerprint = sequence.generate_state(8).tobytes().hex()
    rng = np.random.default_rng(sequence)
    strength = float(rng.uniform(*cfg['replicate_strength_range']))
    nuisance = int(rng.integers(0, 2**63-1))
    p = draw_parameters(m,c,cfg['severity_mapping'][severity],strength,nuisance) if m else {}
    kernel, extra = generate_kernel(m,c,p) if m else (c['r'].copy(),{})
    constrained, reasons = constrain(kernel,c,p) if m else (kernel.copy(),[])
    pair = rng.choice(cfg['healthy_residual_parent_pools'][split],2,replace=False)
    weight = float(rng.uniform(.25,.75))
    fraction = cfg['observation']['measurement_residual_fraction']
    noise = fraction*(weight*residuals[pair[0]]+(1-weight)*residuals[pair[1]])
    final = constrained+noise
    if not np.isfinite(kernel).all() or not np.isfinite(final).all(): reasons.append('NONFINITE_FULL_GRID')
    if not np.array_equal(kernel,constrained): reasons.append('STOP_CONSTRAINT_CHANGED_RESPONSE')
    record = dict(parameters=p,auxiliary=extra,strength=strength,stream_key=key,stream_fingerprint=fingerprint,
                  healthy_parent_indices=pair.tolist(),measurement_weight=weight,measurement_fraction=fraction)
    return kernel, constrained, final, record, reasons


def replay(c, residuals, m, record):
    kernel, extra = generate_kernel(m,c,record['parameters']) if m else (c['r'].copy(),{})
    pair = record['healthy_parent_indices']; w = record['measurement_weight']
    noise = record['measurement_fraction']*(w*residuals[pair[0]]+(1-w)*residuals[pair[1]])
    return kernel, kernel+noise


def generate(out, cfg):
    with np.load(ROOT/'Output/baseline_artifacts.npz') as z:
        base = {k:z[k] for k in z.files}
    c = context(base)
    if base['traces'].shape != (64,len(c['f'])): raise ValueError('STOP_HEALTHY_BASELINE_SHAPE')
    residuals = base['traces']-np.median(base['traces']-c['r'],axis=1)[:,None]-c['r']
    manifest=[]; records=[]; attempts=[]; failures=[]; arrays={k:[] for k in ['kernel','constrained','final']}
    attempts_fields=['sample_id','split','fault_module_id','severity','replicate','attempt','parent_seed','stream_key','stream_fingerprint','accepted','reasons']
    (out/'rejected').mkdir()
    for split in SPLITS:
        slots=[(m,sev,rep) for m in cfg['modules'] for sev in SEVERITIES
               for rep in range(1,cfg['per_module_severity_quota'][split]+1)]
        slots += [(None,'normal',rep) for rep in range(1,cfg['normal_quota'][split]+1)]
        for m,sev,rep in slots:
            mid=m['fault_module_id'] if m else ''
            sid=f'{split.upper()}_{mid or "NORMAL"}_{sev}_{rep:03d}'
            for attempt in range(1,cfg['max_attempts']+1):
                kernel,constrained,final,record,reasons=sample(m,c,residuals,cfg,split,sev,rep,attempt)
                row=dict(sample_id=sid,split=split,fault_module_id=mid,severity=sev,replicate=rep,
                         attempt=attempt,parent_seed=cfg['split_seeds'][split],
                         stream_key=json.dumps(record['stream_key']),stream_fingerprint=record['stream_fingerprint'],
                         accepted=not reasons,reasons='|'.join(reasons))
                attempts.append(row)
                if reasons:
                    failures.append(row)
                    np.savez_compressed(out/'rejected'/f'{sid}_{attempt}.npz',kernel=kernel,final=final)
                    if 'STOP_CONSTRAINT_CHANGED_RESPONSE' in reasons: break
                    continue
                manifest.append(dict(sample_id=sid,split=split,fault_module_id=mid,module_name=m['module_name'] if m else '正常',
                    system_state=m['system_state'] if m else 'normal',candidate_subnet=m['candidate_subnet'] if m else '',
                    mode_id=m['mode_id'] if m else 'healthy',kernel_name=m['kernel_name'] if m else 'healthy_residual_resampling',
                    severity=sev,replicate=rep,parent_seed=cfg['split_seeds'][split],attempt=attempt,
                    stream_key=json.dumps(record['stream_key']),stream_fingerprint=record['stream_fingerprint'],
                    parameter_evidence_level='B',ambiguity_group_id='AMB_REF_01' if mid in ['SA16_01','SA16_08'] else '',
                    array_index=len(manifest),quality_status='PASS',curve_file='formal_curves.npz'))
                records.append(dict(sample_id=sid,**record))
                for key,val in [('kernel',kernel),('constrained',constrained),('final',final)]: arrays[key].append(val)
                break
            else:
                reasons=['QUOTA_EXHAUSTED_200_ATTEMPTS']
            if reasons:
                csvwrite(out/'generation_attempt_log.csv',attempts,attempts_fields)
                csvwrite(out/'generation_failure_ledger.csv',failures,attempts_fields)
                raise ValueError('STOP_QUOTA_OR_CONSTRAINT: '+sid+' '+str(reasons))
    csvwrite(out/'generation_attempt_log.csv',attempts,attempts_fields)
    csvwrite(out/'generation_failure_ledger.csv',failures,attempts_fields)
    csvwrite(out/'formal_sample_manifest.csv',manifest)
    dump(out/'formal_sample_manifest.json',manifest)
    dump(out/'sample_replay_records.json',records)
    csvwrite(out/'module_parameter_records.csv',[dict(sample_id=r['sample_id'],
        **{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items() if k!='sample_id'}) for r in records])
    arrays={k:np.asarray(v) for k,v in arrays.items()}
    np.savez_compressed(out/'formal_curves.npz',frequency=c['f'],rrs=c['r'],
        valid_mask=np.array([False]*2+[True]*(len(c['f'])-4)+[False]*2),**arrays)
    for split in SPLITS:
        csvwrite(out/f'{split}_manifest.csv',[r for r in manifest if r['split']==split])
    validate(out,cfg,base,c,residuals,manifest,records,arrays)
    return base,manifest,arrays


def validate(out,cfg,base,c,residuals,rows,records,arrays):
    checks={}; lookup={m['fault_module_id']:m for m in cfg['modules']}
    for split in SPLITS:
        for mid in lookup:
            for sev in SEVERITIES:
                assert sum(r['split']==split and r['fault_module_id']==mid and r['severity']==sev for r in rows)==cfg['per_module_severity_quota'][split]
        assert sum(r['split']==split and r['system_state']=='normal' for r in rows)==cfg['normal_quota'][split]
    checks['quota_1200_600_300_300']=len(rows)==1200
    errors=[]
    for i,(r,p) in enumerate(zip(rows,records)):
        m=lookup.get(r['fault_module_id'])
        if m:
            lo,hi=p['parameters']['allowed_range'];assert lo-1e-12<=p['parameters']['value']<=hi+1e-12
            assert np.array_equal(p['parameters']['allowed_range'],m['resolved_parameter_range'])
        k,f=replay(c,residuals,m,p)
        k2,c2,f2,r2,reasons=sample(m,c,residuals,cfg,r['split'],r['severity'],r['replicate'],r['attempt'])
        assert not reasons and r2==p_without_id(p)
        errors.append(dict(sample_id=r['sample_id'],parameter_replay_kernel_max_error=float(np.max(abs(k-arrays['kernel'][i]))),
            parameter_replay_final_max_error=float(np.max(abs(f-arrays['final'][i]))),
            seed_replay_final_max_error=float(np.max(abs(f2-arrays['final'][i])))))
    csvwrite(out/'replay_error_report.csv',errors)
    checks['replay_max_error']=max(max(r[k] for k in r if k!='sample_id') for r in errors)
    checks['no_constraint_change']=bool(np.array_equal(arrays['kernel'],arrays['constrained']))
    checks['finite']=all(np.isfinite(a).all() for a in arrays.values())
    checks['unique_ids']=len({r['sample_id'] for r in rows})==1200
    checks['unique_rng_streams']=len({r['stream_fingerprint'] for r in rows})==1200
    checks['parent_pool_disjoint']=all(not set(cfg['healthy_residual_parent_pools'][s])&set(cfg['healthy_residual_parent_pools'][t]) for i,s in enumerate(SPLITS) for t in SPLITS[i+1:])
    split=np.array([r['split'] for r in rows]); states=np.array([r['system_state'] for r in rows])
    kernel_dist=squareform(pdist(arrays['kernel'],metric='chebyshev'))
    final_dist=squareform(pdist(arrays['final'],metric='chebyshev'))
    tol=cfg['overlap_policy']['exact_tolerance_db']
    cross_split=np.triu(split[:,None]!=split[None,:],1)
    cross_state=np.triu(states[:,None]!=states[None,:],1)
    checks['cross_split_final_duplicate_pairs']=int(np.sum(cross_split&(final_dist<=tol)))
    checks['cross_split_kernel_duplicate_pairs']=int(np.sum(cross_split&(kernel_dist<=tol)))
    checks['cross_system_exact_kernel_pairs']=int(np.sum(cross_state&(kernel_dist<=tol)))
    checks['cross_system_exact_final_pairs']=int(np.sum(cross_state&(final_dist<=tol)))
    duplicate_rows=[]
    for i,j in zip(*np.where(cross_split&((kernel_dist<=tol)|(final_dist<=tol)))):
        duplicate_rows.append(dict(sample_a=rows[i]['sample_id'],sample_b=rows[j]['sample_id'],
            final_max_error=final_dist[i,j],kernel_max_error=kernel_dist[i,j],
            note='shared deterministic template is not a repeated final observation'))
    csvwrite(out/'cross_split_duplicate_audit.csv',duplicate_rows,['sample_a','sample_b','final_max_error','kernel_max_error','note'])
    checks['kernel_duplicates_note']='Normal RRS templates necessarily repeat; frozen deterministic kernels can repeat. Leakage gate checks final observations, IDs, random streams and residual parents; all template repeats disclosed.'
    dump(out/'data_isolation_report.json',checks)
    assert checks['replay_max_error']==0,'STOP_REPLAY'
    assert all(checks[k] for k in ['quota_1200_600_300_300','no_constraint_change','finite','unique_ids','unique_rng_streams','parent_pool_disjoint'])
    assert checks['cross_split_final_duplicate_pairs']==0,'STOP_FINAL_DUPLICATE'
    assert checks['cross_system_exact_kernel_pairs']==0 and checks['cross_system_exact_final_pairs']==0,'STOP_SYSTEM_RESPONSE_CONFLICT'
    overlap=[]; ids=list(lookup)
    for scope in ['all','train']:
        mask=np.ones(len(rows),bool) if scope=='all' else split=='train'
        for ai,mid in enumerate(ids):
            ia=[i for i,r in enumerate(rows) if mask[i] and r['fault_module_id']==mid]
            for other in ids[ai+1:]:
                ib=[i for i,r in enumerate(rows) if mask[i] and r['fault_module_id']==other]
                shape_dist=[]
                for sev in SEVERITIES:
                    units=[]
                    for indices in [ia,ib]:
                        v=arrays['kernel'][[i for i in indices if rows[i]['severity']==sev],2:-2]-c['r'][2:-2]
                        units.append(np.mean(v/np.maximum(np.sqrt(np.mean(v*v,axis=1)),1e-12)[:,None],axis=0))
                    shape_dist.append(float(np.sqrt(np.mean((units[0]-units[1])**2))))
                exact=int(np.sum(kernel_dist[np.ix_(ia,ib)]<=tol));distance=float(np.median(shape_dist))
                overlap.append(dict(scope=scope,module_a=mid,module_b=other,same_route=lookup[mid]['system_state']==lookup[other]['system_state'],
                    kernel_exact_pairs=exact,final_exact_pairs=int(np.sum(final_dist[np.ix_(ia,ib)]<=tol)),
                    cross_sample_pairs=len(ia)*len(ib),median_unit_shape_distance=distance,
                    code=2 if exact else 1 if distance<.05 else 0))
    csvwrite(out/'overlap_pairs.csv',overlap)
    # Counterfactual equivalence is kept separate from independently drawn sample pairs.
    equivalence=[]
    for r,p in zip(rows,records):
        if r['fault_module_id']=='SA16_01':
            k,_=generate_kernel(lookup['SA16_08'],c,p['parameters'])
            equivalence.append(dict(sample_id=r['sample_id'],group_id='AMB_REF_01',
                same_parameter_kernel_error=float(np.max(abs(k-arrays['kernel'][r['array_index']]))),
                interpretation='counterfactual same-parameter mechanism check, not another generated sample'))
    csvwrite(out/'ambiguity_structural_equivalence.csv',equivalence)
    stats=[];severity=[]; train_summary=[]
    for mid,m in lookup.items():
        for split_name in SPLITS:
            med=[]
            for sev in SEVERITIES:
                ix=[i for i,r in enumerate(rows) if r['fault_module_id']==mid and r['split']==split_name and r['severity']==sev]
                km=[metrics(arrays['kernel'][i],c['r'])['rms_db'] for i in ix]
                fm=[metrics(arrays['final'][i],c['r'])['rms_db'] for i in ix]
                med.append(float(np.median(km)))
                stats.append(dict(fault_module_id=mid,split=split_name,severity=sev,n=len(ix),kernel_rms_min=min(km),
                    kernel_rms_median=np.median(km),kernel_rms_max=max(km),final_rms_median=np.median(fm)))
            nonmono=0;final_nonmono=0
            for rep in range(1,cfg['per_module_severity_quota'][split_name]+1):
                ix=[next(i for i,r in enumerate(rows) if r['fault_module_id']==mid and r['split']==split_name and r['severity']==sev and r['replicate']==rep) for sev in SEVERITIES]
                nonmono+=int(np.any(np.diff([metrics(arrays['kernel'][i],c['r'])['rms_db'] for i in ix])<0))
                final_nonmono+=int(np.any(np.diff([metrics(arrays['final'][i],c['r'])['rms_db'] for i in ix])<0))
            severity.append(dict(fault_module_id=mid,split=split_name,median_nondecreasing=bool(np.all(np.diff(med)>=0)),
                independent_replicate_triplets=cfg['per_module_severity_quota'][split_name],kernel_nonmonotone_triplets=nonmono,
                final_nonmonotone_triplets=final_nonmono,note='independent draws by severity, not a paired causal severity sweep'))
    csvwrite(out/'module_response_summary.csv',stats);csvwrite(out/'severity_consistency_report.csv',severity)
    for m in cfg['modules']:
        vals=[metrics(arrays['final'][i],c['r'])['rms_db'] for i,r in enumerate(rows) if r['split']=='train' and r['fault_module_id']==m['fault_module_id']]
        train_summary.append(dict(fault_module_id=m['fault_module_id'],train_rms_mean=np.mean(vals),train_rms_std=np.std(vals),n=len(vals)))
    csvwrite(out/'train_only_response_statistics.csv',train_summary)
    composition=[]
    for state in ['normal','amp_error','freq_error','ref_error']:
        counts={s:sum(r['split']==s and r['system_state']==state for r in rows) for s in SPLITS}
        composition.append(dict(system_state=state,candidate_modules=sum(m['system_state']==state for m in cfg['modules']),**counts,total=sum(counts.values())))
    csvwrite(out/'dataset_composition.csv',composition)
    dump(out/'train_class_weights.json',{r['system_state']:600/(4*r['train']) for r in composition})
    noise=arrays['final']-arrays['kernel']
    csvwrite(out/'kernel_final_difference.csv',[dict(sample_id=r['sample_id'],constraint_max_change=float(np.max(abs(arrays['kernel'][i]-arrays['constrained'][i]))),
        observation_residual_rms=float(np.sqrt(np.mean(noise[i,2:-2]**2))),source='0.1 weighted frozen healthy residuals; no clipping/recentering/feature scaling') for i,r in enumerate(rows)])
    dump(out/'quality_checks.json',dict(status='DATA_CHECKS_PASSED',**checks))


def p_without_id(record):
    return {k:v for k,v in record.items() if k!='sample_id'}


def refresh_hashes(out):
    items=[dict(path=str(p.relative_to(out)),sha256=sha(p),bytes=p.stat().st_size)
           for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['output_hashes.csv','output_hashes.sha256']]
    csvwrite(out/'output_hashes.csv',items)
    (out/'output_hashes.sha256').write_text(sha(out/'output_hashes.csv')+'  output_hashes.csv\n',encoding='ascii')


def main(out):
    if out.exists(): raise FileExistsError('Refuse historical output overwrite')
    cfg,digest=freeze(out)
    try:
        base,rows,arrays=generate(out,cfg)
        from tools.build_sa16_formal_evidence import build
        build(out,cfg,base,rows,arrays)
        assert sha(out/'frozen_protocol.json')==digest
        assert all(sha(Path(p))==h for p,h in cfg['input_code_hashes'].items()),'STOP_INPUT_CODE_CHANGED'
        dump(out/'generation_status.json',dict(status='GENERATED_AND_DATA_VALIDATED_AWAITING_VISUAL_QA',samples=len(rows),
            protocol_sha256=digest,no_training_or_diagnosis=True))
    except Exception as exc:
        dump(out/'generation_status.json',dict(status='STOPPED',error=repr(exc),protocol_sha256=digest))
        refresh_hashes(out)
        raise
    refresh_hashes(out)
    print(json.dumps(json.loads((out/'quality_checks.json').read_text(encoding='utf-8')),ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
