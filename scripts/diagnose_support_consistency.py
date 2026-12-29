"""Training-only diagnostic of featurewise versus common-condition support.

This does not create a new deployed scorer, search parameters or read development.
Severity is used only to define reference conditions in each training partition;
held-out severity is never used in compatibility calculation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json,read_jsonl,write_json,digest
from spectrum_brb.inference.taxonomy import MODULE_IDS


def diagnose(root,out):
    out.mkdir(parents=True,exist_ok=False)
    features=pd.read_csv(root/'data/training/features.csv',float_precision='round_trip').set_index('sample_id')
    manifest=pd.read_csv(root/'data/training/manifest.csv').set_index('sample_id')
    frame=manifest.join(features,validate='one_to_one')
    isolation=read_json(root/'data/training_oof/isolation.json')
    parent=root/'results/support_gap_study_20261229/experiment'
    frozen=read_json(parent/'selection_freeze.json')['selected']
    predictions={r['sample_id']:r for r in read_jsonl(parent/f'predictions/training_GapLearned_{frozen["seed"]}_predictions.jsonl')}
    index=read_jsonl(root/'data/training_oof/rows.jsonl')
    rows=[];supports=[]
    for partition in isolation:
        fold=partition['fold'];fit_ids=partition['fit_ids'];held_ids=partition['holdout_ids']
        assert not set(fit_ids)&set(held_ids)
        training=frame.loc[fit_ids];assert set(training.split)=={'train'}
        model=read_json(root/f'models/training_folds/fold{fold}/upstream.json')['module_model']
        held=[r for r in index if r['fold']==fold]
        sample_ids=[r['sample_id'] for r in held]
        assert set(sample_ids)<=set(held_ids)
        for mid in MODULE_IDS:
            profile=model['profiles'][mid];names=list(profile['references'])
            ref=training[training.fault_module_id.isin(profile['pooled_ids'])]
            observed=features.loc[sample_ids,names].to_numpy(float)
            width=np.array([profile['references'][name]['width'] for name in names])
            compatible=[]
            for severity in ['light','mid','severe']:
                subset=ref[ref.severity==severity]
                assert len(subset)>=2, (fold,mid,severity,len(subset))
                lo,hi=np.quantile(subset[names].to_numpy(float),[.1,.9],axis=0)
                distance=np.maximum(np.maximum(lo-observed,observed-hi),0)/width
                compatible.append(np.exp(-.5*np.minimum(distance,40.)**2))
                supports.append(dict(fold=fold,module=mid,condition=severity,n=len(subset)))
            mu=np.stack(compatible,axis=1)
            independent=mu.max(axis=1).mean(axis=1)
            common=mu.mean(axis=2).max(axis=1)
            conflict=independent-common
            assert np.min(conflict)>=-1e-12
            for i,row in enumerate(held):
                pred=predictions[row['sample_id']]
                rows.append(dict(sample_id=row['sample_id'],fold=fold,truth=row['truth'],module=mid,
                    correct_module=mid==row['truth'],active=mid in pred['ranking'],
                    in_current_top3=mid in pred['ranking'][:3],current_prediction=mid==pred['ranking'][0],
                    current_top3_hit=pred['Top3'],independent_support=independent[i],
                    common_condition_support=common[i],conflict=max(float(conflict[i]),0.)))
    details=pd.DataFrame(rows);details.to_csv(out/'module_condition_consistency.csv',index=False)
    pd.DataFrame(supports).to_csv(out/'condition_reference_counts.csv',index=False)
    categories={
        'true_modules':details[details.correct_module],
        'wrong_top3_candidates':details[~details.correct_module&details.in_current_top3],
        'wrong_first_candidates':details[~details.correct_module&details.current_prediction]}
    summary=[]
    for name,part in categories.items():
        summary.append(dict(group=name,n=len(part),nonzero=int((part.conflict>1e-12).sum()),
            mean=float(part.conflict.mean()),median=float(part.conflict.median()),
            q90=float(part.conflict.quantile(.9)),maximum=float(part.conflict.max())))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    true=details[details.correct_module].set_index('sample_id')
    wrong=details[~details.correct_module&details.current_prediction].copy()
    wrong['true_conflict']=wrong.sample_id.map(true.conflict)
    wrong['wrong_minus_true']=wrong.conflict-wrong.true_conflict
    wrong.to_csv(out/'wrong_first_pairs.csv',index=False)
    paired=dict(n=len(wrong),wrong_more_conflict=int((wrong.wrong_minus_true>1e-12).sum()),
                true_more_conflict=int((wrong.wrong_minus_true < -1e-12).sum()),
                tied=int((wrong.wrong_minus_true.abs()<=1e-12).sum()))
    write_json(out/'analysis.json',dict(training_only=True,new_searches=0,development_read=False,test_read=False,
        formula='C=mean_j(max_level mu)-max_level(mean_j mu); original widths retained',
        note='Diagnostic conditional references, not adopted scoring or an accuracy improvement',
        summary=summary,wrong_first_pairs=paired,minimum_condition_reference_n=min(r['n'] for r in supports),
        input_hashes={str(p.relative_to(root)):digest(p) for p in
                     [root/'data/training/features.csv',root/'data/training/manifest.csv',root/'data/training_oof/isolation.json',
                      parent/'selection_freeze.json',Path(__file__).resolve()]}))
    print(pd.DataFrame(summary).to_string(index=False));print(paired)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();diagnose(a.root,a.out)
