"""Frozen SA16 Chapter 3 run. No curve generation or Chapter 4 optimization."""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime
import io
import json
import os
from pathlib import Path
import pickle
import platform
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Use the installed runtime's DLLs and deterministic single-thread numerical work.
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'
if os.name == 'nt':
    os.environ['PATH'] = str(Path(sys.prefix)/'Library/bin') + os.pathsep + os.environ['PATH']
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits
import cma
from BRB import aggregator
from BRB.gating_prior import GatingPriorFusion, logit, softmax
from BRB.sa16_adapter import MODULE_IDS, SYSTEM_CLASSES, ROUTES, PARAMETER_NAMES, Calibration, route_and_rank, decompose_error
from BRB.sa16_scoring import RULES, LIMITS, fit_scales, score, project_parameters, all_local
from features.feature_extraction import extract_system_features, _default_frequency_axis
from methods.hcf_adapter import HCFAdapter
from methods.brb_mu_adapter import BRBMUAdapter
from methods.dbrb_adapter import DBRBAdapter
from methods.sa16_training_cache import CachedBRBP, CachedAIBRB
from pipelines.sa16_frozen_data import load_frozen_data, sha256

METHODS = {'HCF': HCFAdapter, 'BRB-P': CachedBRBP, 'BRB-MU': BRBMUAdapter,
           'DBRB': DBRBAdapter, 'A-IBRB': CachedAIBRB}
ORDER = ['HBRB', *METHODS]
FUSION = {'method': 'gated', 'gated': {'threshold': .55, 'w_min': .82, 'w_max': .95, 'temperature': 1.2}}
SEED = 2025


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist()), encoding='utf-8')


def csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def check_probs(a, n, c):
    a = np.asarray(a, float)
    if a.shape != (n,c) or not np.isfinite(a).all() or (a < 0).any() or not np.allclose(a.sum(axis=1),1,atol=1e-7):
        raise ValueError('Invalid probability output shape/range/normalization')
    return a


def feature_dict(row):
    d = dict(row)
    for alias, field in [('bias','X1'),('ripple_var','X2'),('res_slope','X3'),('df','X4'),('scale_consistency','X5')]:
        d.setdefault(alias,d[field])
    return d


def system_components(rf, features, calibration):
    rf_p = rf.predict_proba(np.array([[features['X%d'%i] for i in range(1,38)]]))[0]
    knowledge = aggregator.system_level_infer_with_sub_brbs(feature_dict(features),calibration=calibration)
    brb_p = np.array([knowledge['probabilities'][s] for s in ['正常','幅度失准','频率失准','参考电平失准']])
    # Compute the actual weight, including the pre-fusion temperature transform.
    temp_p = softmax(logit(rf_p/(rf_p.sum()+1e-10)),1.2)
    conf = float(temp_p.max()); w = .82 if conf < .55 else float(np.clip(.82+(conf-.55)/.45*(.95-.82),.82,.95))
    dyn = GatingPriorFusion(FUSION).fuse(rf_p,brb_p)
    equal = GatingPriorFusion({'method':'linear','linear_weight':.5}).fuse(rf_p,brb_p)
    return {'RF':rf_p,'BRB':brb_p,'Equal':equal,'HBRB':dyn}, w, knowledge


def module_trace(p, evidence, theta, mode='soft'):
    local = all_local(evidence,theta)
    tr = route_and_rank(dict(zip(SYSTEM_CLASSES,p)),{s:v['local_probability'] for s,v in local.items()},mode)
    return tr,local


def metrics(truth, probs):
    pred = np.argmax(probs,axis=1)
    p,r,f,_ = precision_recall_fscore_support(truth,pred,labels=range(4),average='macro',zero_division=0)
    return dict(Accuracy=float(accuracy_score(truth,pred)),Macro_Precision=float(p),Macro_Recall=float(r),Macro_F1=float(f))


def optimization(val_probs, val_evidence, val_truth, out):
    # Module classes are balanced: mean class recall remains explicit.
    groups={m:np.flatnonzero(val_truth==m) for m in MODULE_IDS}
    if any(len(g)!=15 for g in groups.values()): raise ValueError('Validation module quota')
    es=cma.CMAEvolutionStrategy(list(Calibration.initial().values),.3,
        {'seed':SEED,'popsize':12,'maxiter':80,'CMA_diagonal':True,
         'CMA_stds':[.2]*16+[1.]*3,'verbose':-9})
    best=None; history=[]; evaluations=[]; count=0
    while not es.stop():
        solutions=es.ask(); objectives=[]
        for proposed in solutions:
            theta=project_parameters(proposed)
            correct=[]
            for p,e,y in zip(val_probs,val_evidence,val_truth):
                tr,_=module_trace(p,e,theta)
                correct.append(bool(tr['ranking'] and tr['ranking'][0]==y))
            correct=np.asarray(correct); bal=float(np.mean([correct[ix].mean() for ix in groups.values()]))
            objective=1-bal; norm=float(np.linalg.norm(theta)); count+=1
            key=(-bal,norm,count); selected=best is None or key<best['key']
            if selected:best={'key':key,'theta':theta.tolist(),'validation_balanced_accuracy':bal,'candidate':count}
            objectives.append(objective)
            evaluations.append(dict(candidate=count,generation=len(history),objective=objective,balanced_accuracy=bal,
                                    parameter_l2=norm,selected=selected,theta=json.dumps(theta.tolist())))
        es.tell(solutions,objectives)
        history.append(dict(generation=len(history),generation_best=min(objectives),historical_best=1-best['validation_balanced_accuracy']))
        if len(history)%5==0: print('optimization generation',len(history),'validation BA',best['validation_balanced_accuracy'],flush=True)
    dump(out/'optimization/best_parameters.json',{**best,'stop':{k:str(v) for k,v in es.stop().items()}})
    csv(out/'optimization/tie_break_trace.csv',evaluations);csv(out/'optimization/convergence.csv',history)
    return np.array(best['theta'])


def audit_fitted(model):
    if isinstance(model,HCFAdapter):
        if model.classifier is None or any(g is None for g in model.gmm_models.values()):raise RuntimeError('HCF fallback')
    elif hasattr(model,'rule_beliefs'):
        if model.rule_beliefs is None or not np.isfinite(model.rule_beliefs).all():raise RuntimeError('Rule fit failed')
    elif isinstance(model,DBRBAdapter):
        if any(getattr(model,'layer%d_model'%i) is None for i in (1,2,3)):raise RuntimeError('DBRB layer missing')
    elif not model.source_models: raise RuntimeError('BRB-MU source fit missing')


def model_size(model):
    if isinstance(model,HCFAdapter):
        gs=list(model.gmm_models.values())
        count=sum(g.n_components for g in gs)
        params=sum(g.means_.size+g.covariances_.size+g.weights_.size for g in gs)+model.classifier.coef_.size+model.classifier.intercept_.size
        return 'GMM components',count,int(params)
    if hasattr(model,'rule_beliefs'):
        rules=len(model.rule_beliefs)
        if hasattr(model,'intervals'): extra=sum(len(v) for v in model.intervals.values())
        else: extra=model.rule_centers.size
        return 'Observed interval rules' if hasattr(model,'intervals') else 'Antecedent centers',rules,int(model.rule_beliefs.size+extra)
    layers=[getattr(model,'layer%d_model'%i) for i in (1,2,3)] if isinstance(model,DBRBAdapter) else list(model.source_models.values())
    params=sum(np.asarray(m['means']).size+np.asarray(m['stds']).size+np.asarray(m['priors']).size for m in layers)
    if isinstance(model,BRBMUAdapter):params+=len(model.source_weights)
    return 'Layer-class prototypes' if isinstance(model,DBRBAdapter) else 'Source-class prototypes',sum(len(m['means']) for m in layers),int(params)


def trace_history(out):
    paths=[ROOT/'pipelines/compare_methods.py',ROOT/'Output/compare_methods_400_stratified/comparison_table.csv',
           ROOT/'Output/compare_methods_400_stratified/metrics_provenance.json',ROOT/'Output/compare_methods_800_stratified/comparison_table.csv']
    dump(out/'audit/historical_module_sources.json',{str(p):sha256(p) for p in paths if p.exists()})
    (out/'audit/baseline_module_provenance.md').write_text('''# 旧模块结果来源与本轮适配
当前compare_methods.py:1078-1121显式执行Module Flat：新建同一适配器，以异常训练样本的模块标签调用fit，再以system_proba作为扁平模块分布。不是新增外部分类器。
旧400/800汇总表含五种方法的模块Top-1/3；metrics_provenance.json记录旧数据入口。未找到可封闭证明每一个旧模块指标的逐样本预测及完整当次源码快照，故不把旧数字当成已独立复现。当前源码提供可执行的既有扁平路径，本轮实际重新训练和保存预测。
旧入口用训练和测试标签并集建立稠密映射；本轮改为预先固定SA16_01至16，不读取测试真值定义类别。正常样本不参与模块训练或评价。模块flat使用同类方法，不称为原文献原生分层定位。
五方法是仓库内适配实现：HCF为多源GMM编码和逻辑回归；BRB-P为中心匹配及信度表约束训练；BRB-MU为多源高斯原型及可靠性融合；DBRB为三层高斯原型与特征重要度选择；A-IBRB为区间组合规则。名称保留不代表独立验证了被引用文献的完整复现。
''',encoding='utf-8')


def run(out,data_dir):
    out.mkdir(parents=True,exist_ok=False)
    for folder in ('audit','config','models','predictions','tables','optimization','logs','source_snapshot'):(out/folder).mkdir()
    frame,arrays,protocol,input_hashes=load_frozen_data(data_dir)
    sources=[p for d in ('BRB','methods','features','baseline','config','pipelines') for p in (ROOT/d).rglob('*') if p.suffix in ('.py','.json') and '__pycache__' not in str(p)]
    source_hashes={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    for p in sources:
        q=out/'source_snapshot'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    base_path=ROOT/'Output/baseline_artifacts.npz'
    with np.load(base_path,allow_pickle=False) as z: upper=z['upper'].copy();lower=z['lower'].copy();rrs=z['rrs'].copy()
    if not np.array_equal(rrs,arrays['rrs']):raise ValueError('Baseline mismatch')
    if not np.allclose(_default_frequency_axis(len(rrs)),arrays['frequency'],rtol=0,atol=1e-4):raise ValueError('Feature frequency-axis assumption mismatch')
    dump(out/'config/pre_run_protocol.json',dict(seed=SEED,rf_seed=42,rf_features=['X%d'%i for i in range(1,38)],
        rules=RULES,limits=LIMITS,score_formula='1+3*mean(clip(directional_standardized_feature,0,1))',
        normal_center='TRAIN normal median',scale='TRAIN all abs-deviation P95; <=1e-12 neutral',
        priors='uniform within 9/3/4',routes=ROUTES,parameters=PARAMETER_NAMES,initial=Calibration.initial().values,
        ambiguity='SA16_01==SA16_08 evidence and calibration; 19 slots/18 effective dimensions',
        optimizer=dict(objective='1-module balanced accuracy',sample_scope='240 validation anomalies',rank_loss=0,expert_regularization=0,
            sigma=.3,maxiter=80,popsize=12,bounds=[.1,5.],tie='BA descending, projected L2 ascending, earliest'),
        fusion=FUSION,system_calibration='source defaults + SA16 normal training quantiles; no historical optimized configs',
        module_flat='existing compare_methods.py branch, fixed16 label order',
        timing='same first32 abnormal TRAIN samples; 2 warmups, 3 repeats, one sample/call; excludes common extraction; single numerical thread',
        missing_output='miss on all Top-K; explicit no-output column',sorting='score descending then SA16 ID',
        knowledge_branch='existing aggregator LayeredBRBEngine path explicitly pinned; no ER substitution'))
    dump(out/'config/input_hashes.json',dict(data=input_hashes,baseline=sha256(base_path),sources=source_hashes))
    trace_history(out)
    # No validation/test feature is used to fit any scale or choose a rule.
    feature_rows={};names=None
    def extract(split):
        nonlocal names
        sub=frame[frame.split==split].sort_values('array_index')
        result=[]
        for row in sub.itertuples():
            f=extract_system_features(arrays['final'][row.array_index],rrs,(upper,lower))
            if names is None:names=list(f)
            if list(f)!=names or not np.isfinite(list(f.values())).all():raise ValueError('Feature schema/nonfinite')
            result.append(f)
        feature_rows[split]=result
        csv(out/('features_'+split+'.csv'),[dict(sample_id=r.sample_id,**f) for r,f in zip(sub.itertuples(),result)])
        return sub,np.array([[f[n] for n in names] for f in result])
    tr,Xtr=extract('train'); ytr=np.array([SYSTEM_CLASSES.index(s) for s in tr.system_state])
    scales=fit_scales(feature_rows['train'],ytr==0)
    normal=Xtr[ytr==0]
    calibration=aggregator.DEFAULT_CALIBRATION.copy()
    calibration['normal_quantiles']={'median':dict(zip(names,np.median(normal,axis=0))), 'p95':dict(zip(names,np.quantile(normal,.95,axis=0)))}
    aggregator._NORMAL_FEATURE_STATS=calibration['normal_quantiles']
    if aggregator._LEGACY_BRB_AVAILABLE:raise RuntimeError('Unexpected system branch change')
    initialization=[]
    for m in protocol['modules']:
        mid=m['fault_module_id']; state=m['system_state']
        initialization.append(dict(module_id=mid,module_name=m['module_name'],state=state,
            features=json.dumps(RULES[mid]),formula='1+3*mean(clip(direction*(x-center)/scale,0,1)); abs for absolute',
            scales=json.dumps({f:scales[f] for f,_ in RULES[mid]}),uniform_prior=1/len(ROUTES[state]),
            source='researcher-set response-direction knowledge; normal training labels only for centers; no module-label fit',limitation=LIMITS[mid]))
    csv(out/'tables/module_initialization.csv',initialization)
    dump(out/'config/initialization_frozen.json',dict(scales=scales,feature_order=names,system_calibration=calibration,rules=RULES))
    rf=RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_split=4,min_samples_leaf=2,random_state=42,class_weight='balanced',n_jobs=1)
    rf.fit(Xtr[:,:37],ytr)
    print('RF trained, module initialization frozen',flush=True)
    models={}; training=[]; failures=[]
    abnormal=np.flatnonzero(tr.fault_module_id.to_numpy()!='')
    ymod=np.array([MODULE_IDS.index(m) for m in tr.iloc[abnormal].fault_module_id])
    for name,cls in METHODS.items():
        models[name]={}
        for task,X,y in [('system',Xtr,ytr),('module',Xtr[abnormal],ymod)]:
            print('fit',name,task,flush=True);np.random.seed(SEED)
            model=cls();capture=io.StringIO();start=time.perf_counter()
            try:
                with contextlib.redirect_stdout(capture):model.fit(X,y,None,{'feature_names':names})
                audit_fitted(model)
                logs=capture.getvalue()
                if any(word in logs.lower() for word in ['not available','fallback','error']):raise RuntimeError('Unexpected baseline training fallback: '+logs)
                check_probs(model.predict(X[:2],{'feature_names':names})['system_proba'],2,4 if task=='system' else 16)
                models[name][task]=model
                with (out/'models'/(name+'_'+task+'.pkl')).open('wb') as stream:pickle.dump(model,stream)
                kind,count,params=model_size(model)
                training.append(dict(method=name,task=task,fit_seconds=time.perf_counter()-start,structure_type=kind,
                                     structure_count=count,estimated_scalar_count=params,cache_max_error=getattr(model,'cache_check_error',None)))
            except Exception:
                failures.append(dict(method=name,task=task,error=traceback.format_exc()))
            (out/'logs'/(name+'_'+task+'.log')).write_text(capture.getvalue(),encoding='utf-8')
    csv(out/'tables/fitted_model_sizes.csv',training);dump(out/'audit/method_failures.json',failures)
    va,Xva=extract('validation');val_components=[]
    for f in feature_rows['validation']:val_components.append(system_components(rf,f,calibration)[0]['HBRB'])
    vix=np.flatnonzero(va.fault_module_id.to_numpy()!='')
    val_e=[score(feature_rows['validation'][i],scales) for i in vix]
    theta=optimization(np.array(val_components)[vix],val_e,va.iloc[vix].fault_module_id.to_numpy(),out)
    with (out/'models/rf.pkl').open('wb') as stream:pickle.dump(rf,stream)
    dump(out/'config/evaluation_freeze.json',dict(parameters=theta,initialization_hash=sha256(out/'config/initialization_frozen.json'),
        pre_run_protocol_hash=sha256(out/'config/pre_run_protocol.json'),models={p.name:sha256(p) for p in (out/'models').glob('*.pkl')},
        source_hashes=source_hashes,test_evaluation_started=False))
    print('Selection frozen. Starting one final test evaluation.',flush=True)
    te,Xte=extract('test');yte=np.array([SYSTEM_CLASSES.index(s) for s in te.system_state])
    tax=np.flatnonzero(te.fault_module_id.to_numpy()!='')
    system_rows=[];component_arrays={k:[] for k in ('RF','BRB','Equal','HBRB')};all_system={};knowledge_rows=[]
    for row,f in zip(te.itertuples(),feature_rows['test']):
        comp,w,k=system_components(rf,f,calibration)
        for method,p in comp.items():
            component_arrays[method].append(p)
            system_rows.append(dict(sample_id=row.sample_id,method=method,truth=row.system_state,prediction=SYSTEM_CLASSES[int(np.argmax(p))],
                                    **{'p_'+s:float(v) for s,v in zip(SYSTEM_CLASSES,p)},actual_rf_fusion_weight=w))
        knowledge_rows.append(dict(sample_id=row.sample_id,result=k))
    for k,a in component_arrays.items():component_arrays[k]=check_probs(a,300,4)
    all_system['HBRB']=component_arrays['HBRB']
    for name,parts in models.items():
        if 'system' not in parts:continue
        p=check_probs(parts['system'].predict(Xte,{'feature_names':names})['system_proba'],300,4)
        all_system[name]=p
        for row,v in zip(te.itertuples(),p):
            system_rows.append(dict(sample_id=row.sample_id,method=name,truth=row.system_state,prediction=SYSTEM_CLASSES[int(np.argmax(v))],**{'p_'+s:float(x) for s,x in zip(SYSTEM_CLASSES,v)},actual_rf_fusion_weight=None))
    csv(out/'predictions/system_predictions.csv',system_rows);dump(out/'predictions/knowledge_trace.json',knowledge_rows)
    module_rows=[];traces=[];ablations=[('HBRB','HBRB','soft'),('Hard routing','HBRB','hard'),('All candidates','HBRB','all'),
                                     ('Equal active routes','HBRB','equal'),('RF only system','RF','soft'),('BRB only system','BRB','soft')]
    for name,source,mode in ablations:
        for i in tax:
            row=te.iloc[i]; evidence=score(feature_rows['test'][i],scales)
            trace,local=module_trace(component_arrays[source][i],evidence,theta,mode)
            rank=trace['ranking'];dec=decompose_error(row.fault_module_id,trace)
            moduleset={'SA16_01','SA16_08'}
            module_rows.append(dict(sample_id=row.sample_id,method=name,truth=row.fault_module_id,prediction=rank[0] if rank else 'NO_OUTPUT',
                ranking=json.dumps(rank),**dec,top2=row.fault_module_id in rank[:2],
                ambiguity_group_covered=bool(moduleset.intersection(rank[:3])) if row.fault_module_id in moduleset else None,
                **{'score_'+m:trace['after_adjustment'][m] for m in MODULE_IDS}))
            traces.append(dict(sample_id=row.sample_id,method=name,local=local,**trace))
    for name,parts in models.items():
        if 'module' not in parts:continue
        p=check_probs(parts['module'].predict(Xte[tax],{'feature_names':names})['system_proba'],240,16)
        for i,v in zip(tax,p):
            row=te.iloc[i];rank=[MODULE_IDS[j] for j in np.argsort(-v,kind='stable')];truth=row.fault_module_id
            trace={'ranking':rank,'candidate_ids':list(MODULE_IDS)};dec=decompose_error(truth,trace)
            module_rows.append(dict(sample_id=row.sample_id,method=name,truth=truth,prediction=rank[0],ranking=json.dumps(rank),**dec,
                top2=truth in rank[:2],ambiguity_group_covered=bool({'SA16_01','SA16_08'}.intersection(rank[:3])) if truth in ('SA16_01','SA16_08') else None,
                **{'score_'+m:float(v[j]) for j,m in enumerate(MODULE_IDS)}))
    csv(out/'predictions/module_predictions.csv',module_rows)
    with (out/'predictions/module_traces.jsonl').open('w',encoding='utf-8') as stream:
        for trace in traces:stream.write(json.dumps(trace,ensure_ascii=False)+'\n')
    # Timing runs use fixed TRAIN observations and never select model settings.
    timing=[];bench=abnormal[:32];warm=abnormal[:2]
    for name in ORDER:
        for stage in ('system','module'):
            if name!='HBRB' and stage not in models[name]:continue
            def call(i):
                if name=='HBRB':
                    if stage=='system':return system_components(rf,feature_rows['train'][i],calibration)
                    # Fixed system probability input; module timing excludes upstream RF/knowledge.
                    p=system_inputs[i]
                    return module_trace(p,score(feature_rows['train'][i],scales),theta)
                return models[name][stage].predict(Xtr[i:i+1],{'feature_names':names})
            if name=='HBRB' and stage=='module':system_inputs={i:system_components(rf,feature_rows['train'][i],calibration)[0]['HBRB'] for i in set(bench)|set(warm)}
            for i in warm:call(i)
            for rep in range(3):
                for i in bench:
                    start=time.perf_counter_ns();call(i);elapsed=(time.perf_counter_ns()-start)/1e6
                    timing.append(dict(method=name,stage=stage,repeat=rep,sample_id=tr.iloc[i].sample_id,milliseconds=elapsed))
    csv(out/'tables/timing_measurements.csv',timing)
    dump(out/'audit/runtime.json',dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),numpy=np.__version__,threads=1))
    # Recompute all report tables from the persisted prediction CSVs.
    sp=pd.read_csv(out/'predictions/system_predictions.csv');mp=pd.read_csv(out/'predictions/module_predictions.csv')
    system_table=[];perclass=[]
    for name,g in sp.groupby('method',sort=False):
        yy=np.array([SYSTEM_CLASSES.index(s) for s in g.truth]);pp=g[['p_'+s for s in SYSTEM_CLASSES]].to_numpy()
        system_table.append(dict(method=name,**metrics(yy,pp)))
        cm=confusion_matrix(yy,pp.argmax(axis=1),labels=range(4));csv(out/('tables/system_cm_'+name+'.csv'),[dict(truth=SYSTEM_CLASSES[i],**dict(zip(SYSTEM_CLASSES,row))) for i,row in enumerate(cm)])
        precision,recall,f1,support=precision_recall_fscore_support(yy,pp.argmax(axis=1),labels=range(4),zero_division=0)
        perclass.extend(dict(method=name,label=s,precision=p,recall=r,f1=f,support=int(n)) for s,p,r,f,n in zip(SYSTEM_CLASSES,precision,recall,f1,support))
    csv(out/'tables/system_performance.csv',system_table);csv(out/'tables/system_per_class.csv',perclass)
    module_table=[];module_classes=[]
    for name,g in mp.groupby('method',sort=False):
        if len(g)!=240 or set(g.truth)!=set(MODULE_IDS):raise ValueError('Incomplete module output')
        for row in g.itertuples():
            ranking=json.loads(row.ranking)
            if (row.truth in ranking[:3])!=row.top3:raise ValueError('Top-K export mismatch')
        module_table.append(dict(method=name,Top1=g.top1.mean(),Top2=g.top2.mean(),Top3=g.top3.mean(),MRR=g.reciprocal_rank.mean(),
            candidate_coverage=g.candidate_covered.mean(),mean_candidates=g.candidate_count.mean(),route_excluded=int(g.route_excluded.sum()),
            within_candidate_errors=int(g.within_candidate_top1_error.sum()),no_output=int(g.no_output.sum()),ambiguity_group_top3_coverage=g.ambiguity_group_covered.mean()))
        cm=pd.crosstab(g.truth,g.prediction).reindex(index=MODULE_IDS,columns=[*MODULE_IDS,'NO_OUTPUT'],fill_value=0).fillna(0).astype(int)
        if cm.to_numpy().sum()!=240 or not (cm.sum(axis=1)==15).all():raise ValueError('Module CM/support mismatch')
        cm.to_csv(out/('tables/module_cm_'+name.replace(' ','_')+'.csv'),encoding='utf-8-sig')
        for mid,h in g.groupby('truth'):module_classes.append(dict(method=name,module_id=mid,support=len(h),Top1=h.top1.mean(),Top3=h.top3.mean(),route_excluded=int(h.route_excluded.sum())))
    csv(out/'tables/module_performance.csv',module_table);csv(out/'tables/module_per_class.csv',module_classes)
    sizes=pd.DataFrame(training);timeframe=pd.DataFrame(timing);combined=[]
    for name in ORDER:
        s=next((r for r in system_table if r['method']==name),{});m=next((r for r in module_table if r['method']==name),{})
        t=timeframe[timeframe.method==name];means=t.groupby('stage').milliseconds.mean()
        rows=sizes[(sizes.method==name)&(sizes.task=='system')]
        combined.append(dict(method=name,Accuracy=s.get('Accuracy'),Macro_F1=s.get('Macro_F1'),Top1=m.get('Top1'),Top3=m.get('Top3'),
            system_ms=means.get('system'),module_ms=means.get('module'),serial_sum_ms=means.sum() if len(means)==2 else None,
            structure_type='RF trees + module evidence terms (not ER rules)' if name=='HBRB' else rows.iloc[0].structure_type if len(rows) else 'FAILED',
            structure_count=len(rf.estimators_) if name=='HBRB' else int(rows.iloc[0].structure_count) if len(rows) else None,
            fitted_scalar_count=None if name=='HBRB' else int(rows.iloc[0].estimated_scalar_count) if len(rows) else None,
            module_calibration_slots=19 if name=='HBRB' else None))
    csv(out/'tables/comprehensive_results.csv',combined)
    dump(out/'tables/hbrb_structure.json',dict(rf_trees=len(rf.estimators_),rf_nodes=sum(t.tree_.node_count for t in rf.estimators_),
        module_evidence_terms=sum(len(v) for v in RULES.values()),stored_calibration=19,effective_calibration=18,
        standard_brb_rule_count=None,rule_weight_matrix=None,attribute_weight_matrix=None,belief_matrix=None))
    unchanged=all(sha256(data_dir/n)==h for n,h in input_hashes.items()) and all(sha256(ROOT/n)==h for n,h in source_hashes.items())
    dump(out/'validation_report.json',dict(status='EXPERIMENT_COMPLETE_WITH_METHOD_FAILURES' if failures else 'EXPERIMENT_COMPLETE',
        protected_inputs_unchanged=unchanged,system_test_n=300,module_test_n=240,per_module_support=15,unexpected_fallbacks=failures,
        normal_excluded_from_module_objective=True,test_used_for_selection=False,ch4_executed=False,figures_pending=True))
    if not unchanged:raise RuntimeError('Protected input/source changed during run')
    print('EXPERIMENT_COMPLETE',str(out),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=ROOT/'Output/sa16_formal_934_20261026_220048')
    parser.add_argument('--output',type=Path,default=ROOT/'Output'/('sa16_ch3_formal_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    args=parser.parse_args()
    with threadpool_limits(limits=1):run(args.output,args.data)
