# -*- coding: utf-8 -*-
"""Training-only analysis of archived search; never selects new parameters."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, write_json, digest
from spectrum_brb.visualization.training import GROUPS, SEEDS


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=False)
    rows, candidates, sources = [], [], []
    for group, folder, _ in GROUPS:
        for seed in SEEDS:
            path = root/'outputs/validation/pool_baseline'/folder/str(seed)
            records = read_jsonl(path/'candidates.jsonl')
            selected = read_json(path/'selected.json')
            base = records[0]
            best = records[selected['evaluation']]
            assert best['objective'] == selected['objective']
            new = records[1:]
            assert len(new) == 960
            raw = np.array([r['raw_coordinates'] for r in new])
            pars = np.array([r['rho']+r['theta'][16:] for r in new])
            generations = [records[i*12]['selected_objective'] for i in range(1,81)]
            reduction = base['objective'] - best['objective']
            reached95 = next((i+1 for i,v in enumerate(generations)
                              if base['objective']-v >= .95*reduction), None)
            row = dict(group=group,seed=seed,selected_evaluation=best['evaluation'],
                sampled=960,selected_Top1_pct=100*best['Top1'],selected_Top3_pct=100*best['Top3'],
                initial_objective=base['objective'],selected_objective=best['objective'],
                objective_reduction=reduction,
                empirical_reduction=base['empirical']-best['empirical'],
                rank_reduction=base['weighted_rank']-best['weighted_rank'],
                regularization_increase=sum(best.get(k,0)-base.get(k,0)
                    for k in ['weighted_pool','weighted_gamma','weighted_alpha']),
                projection_pct=100*np.mean([r['projected'] for r in new]),
                raw_amp_rho_below_zero_pct=100*np.mean(raw[:,0]<0),
                unique_projected_at_12_decimals=len(np.unique(np.round(pars,12),axis=0)),
                feasible_candidates=sum(r['feasible'] for r in new),
                both_training_metrics_strictly_improved=sum(r['Top1_hits']>278 and r['Top3_hits']>395 for r in new),
                generation_95pct_selected_objective_reduction=reached95,
                rho_amp=best['rho'][0],rho_freq=best['rho'][1],rho_ref=best['rho'][2],
                gamma_amp=best['theta'][16],gamma_freq=best['theta'][17],gamma_ref=best['theta'][18])
            np.testing.assert_allclose(reduction,row['empirical_reduction']+row['rank_reduction']-row['regularization_increase'],atol=1e-14)
            rows.append(row)
            candidates.extend(dict(group=group,seed=seed,evaluation=r['evaluation'],
                Top1_hits=r['Top1_hits'],Top3_hits=r['Top3_hits'],objective=r['objective']) for r in new)
            sources.extend(dict(path=p.relative_to(root).as_posix(),sha256=digest(p))
                           for p in [path/'candidates.jsonl',path/'selected.json'])
    pd.DataFrame(rows).to_csv(output/'training_diagnosis.csv',index=False,encoding='utf-8-sig')
    data=pd.DataFrame(candidates)
    pareto=[]
    for group, subset in data.groupby('group'):
        points=subset[['Top1_hits','Top3_hits']].drop_duplicates().to_numpy()
        for p in points:
            if not np.any(np.all(points>=p,axis=1)&np.any(points>p,axis=1)):
                matches=subset[(subset.Top1_hits==p[0])&(subset.Top3_hits==p[1])]
                pareto.append(dict(group=group,Top1_hits=int(p[0]),Top3_hits=int(p[1]),
                    Top1_pct=100*p[0]/480,Top3_pct=100*p[1]/480,candidate_records=len(matches)))
    pd.DataFrame(pareto).to_csv(output/'observed_training_frontier.csv',index=False,encoding='utf-8-sig')
    write_json(output/'scope.json',dict(sources=sources,training_records=5760,
        training_samples=480,search_started=False,parameter_reselection=False,
        development_prediction_read=False,test_read=False,
        interpretation='Observed training frontier only; not a global optimum or a development guarantee'))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(pareto).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    analyze(a.root.resolve(),a.output.resolve())
