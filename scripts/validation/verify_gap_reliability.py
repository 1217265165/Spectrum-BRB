"""Independent archive recount and scalar penalty checks; no new search."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, write_json, digest
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES
from spectrum_brb.optimization.gap_reliability import evaluate, predict
from spectrum_brb.optimization.pool_parameters import comparison_key
from spectrum_brb.optimization.parameters import objective, rankings
from spectrum_brb.layout import verify_archived_hash, default_output
from spectrum_brb.evaluation.chapters import ranked, metrics
from scripts.validation.run_gap_reliability import training, replay


def verify(root, parent, study, output=None):
    output=output or default_output(root,'verify').parent
    output.mkdir(parents=True,exist_ok=False)
    run = study/'experiment'; protocol = read_json(run/'protocol.json')
    provenance=[verify_archived_hash(root,path,sha) for key in ['input_hashes','code_hashes']
                for path,sha in protocol[key].items()]
    for path, sha in protocol['prepared_hashes'].items(): assert digest(run/'prepared'/path) == sha
    cfg, source, cache, features, references = training(root,parent)
    scalar = np.zeros_like(cache['unstable'])
    for i, row in enumerate(cache['rows']):
        fold = int(cache['fold'][i]); values = features.loc[row['sample_id']]
        for j, mid in enumerate(MODULE_IDS):
            for f, (feature, ref) in enumerate(references[fold]['profiles'][mid].items()):
                for (a,b), c in zip(ref['gaps'],ref['persistence']):
                    x = float(values[feature])
                    if a < x < b:
                        scalar[i,j,f] += (1-c)*.5*min((x-a)/ref['scale'],(b-x)/ref['scale'],40.)**2
    np.testing.assert_allclose(scalar,cache['unstable'],atol=1e-12,rtol=1e-14)
    all_rows, winners, folds = [], [], []
    for seed in cfg['seeds']:
        rows = read_jsonl(run/f'runs/{seed}/candidates.jsonl')
        updates = read_jsonl(run/f'runs/{seed}/search_updates.jsonl')
        assert len(rows) == 961 and len(updates) == 80
        best = rows[0]
        for i, row in enumerate(rows):
            assert i == row['evaluation']
            value = evaluate(cache,row['raw_coordinates'],cfg,source)
            for key in ['Top1_hits','Top3_hits','feasible','projected']: assert value[key] == row[key]
            for key in ['objective','empirical','rank_loss','R_kappa','weighted_kappa','coordinate_displacement','normalized_deficit']:
                np.testing.assert_allclose(value[key],row[key],atol=1e-14,rtol=0)
            np.testing.assert_array_equal(value['projected_coordinates'],row['kappa'])
            best = min((best,row),key=comparison_key)
            assert best['evaluation'] == row['selected_evaluation']
            np.testing.assert_allclose(row['selected_objective'],best['objective'],atol=1e-14,rtol=0)
            p, _ = predict(cache,row['kappa'],source,cfg['x0'])
            for fold in cache['temperatures']:
                ix = cache['fold'] == fold; y = cache['truth'][ix]; q = p[ix]
                m = objective(q,y,cfg['x0'],cfg['x0'],**cfg['coefficients']['Full'])
                order = rankings(q); rr = np.array([1/(list(r).index(t)+1) if t in r else 0. for r,t in zip(order,y)])
                folds.append(dict(seed=seed,evaluation=i,fold=fold,n=int(ix.sum()),
                    Top1_hits=round(m['Top1']*ix.sum()),Top3_hits=round(m['Top3']*ix.sum()),
                    Top1_percent=100*m['Top1'],Top3_percent=100*m['Top3'],MRR=float(rr.mean()),
                    original_objective=m['objective'],empirical=m['empirical'],rank_loss=m['rank_loss'],
                    weighted_kappa=row['weighted_kappa'],fixed_regularizer=row['fixed_regularizer']))
        selected = read_json(run/f'runs/{seed}/selected.json')
        assert best['evaluation'] == selected['evaluation']
        np.testing.assert_allclose(selected['projection_rate'],np.mean([r['projected'] for r in rows[1:]]),atol=1e-14,rtol=0)
        for generation, update in enumerate(updates,1):
            batch = rows[1+(generation-1)*12:1+generation*12]
            order = sorted(range(12),key=lambda i:comparison_key(batch[i])); ranks = [0]*12
            for rank,i in enumerate(order): ranks[i] = rank
            assert ranks == update['solver_ranks'] == [r['solver_rank'] for r in batch]
            np.testing.assert_array_equal(update['raw_tell'],[r['raw_coordinates'] for r in batch])
            np.testing.assert_allclose(update['sample_min_objective'],min(r['objective'] for r in batch),atol=1e-14,rtol=0)
        all_rows += rows; winners.append(selected)
    pd.DataFrame(folds).to_csv(output/'candidate_fold_metrics.csv',index=False)
    freeze = read_json(run/'selection_freeze.json')
    winner = min(winners,key=lambda r:(r['objective'],r['seed']))
    assert winner == freeze['selected']
    initial = evaluate(cache,[0]*3,cfg,source)
    gate = winner['feasible'] and winner['objective'] < initial['objective'] and (
        winner['Top1_hits'] > source['Top1_hits'] or winner['Top3_hits'] > source['Top3_hits'])
    assert gate == freeze['gate_passed']
    assert freeze['protocol_sha256'] == digest(run/'protocol.json')
    assert freeze['selected_file_sha256'] == digest(run/f'runs/{winner["seed"]}/selected.json')
    performance = pd.read_csv(run/'performance.csv')
    predictions = []
    for path in sorted((run/'predictions').glob('*.jsonl')):
        entries = read_jsonl(path); df = ranked(pd.DataFrame(entries))
        assert len(df) == df.sample_id.nunique()
        for r in entries:
            order = np.argsort(-np.array(r['probabilities']),kind='stable')
            assert r['ranking'] == [MODULE_IDS[j] for j in order if r['probabilities'][j] > 0]
            rank = r['ranking'].index(r['truth'])+1 if r['truth'] in r['ranking'] else 17
            assert r['Top1'] == (rank == 1) and r['Top3'] == (rank <= 3)
        scope,group,seed = path.stem.split('_')[:3]
        m = metrics(df); predictions.append(dict(file=path.name,**m))
        if group != 'Chapter3':
            row = performance[(performance.scope==scope)&(performance.group==group)&(performance.seed==int(seed))].iloc[0]
            for key in ['Top1_percent','Top3_percent','MRR']: np.testing.assert_allclose(m[key],row[key],atol=1e-12,rtol=0)
    if not gate:
        assert not list((run/'predictions').glob('development*')) and not (run/'development_access.json').exists()
    fixed_replay = replay(root,cache,[1]*3,source,cfg['x0'],features,references)
    base, _ = predict(cache,[0]*3,source,cfg['x0']); fixed, _ = predict(cache,[1]*3,source,cfg['x0'])
    chosen, _ = predict(cache,winner['kappa'],source,cfg['x0'])
    diagnostics = []
    for label,p in [('FixedReliability',fixed),('SelectedReliability',chosen)]:
        r0,r = rankings(base),rankings(p)
        diagnostics.append(dict(group=label,score_changed_samples=int(np.any(np.abs(base-p)>1e-14,axis=1).sum()),
            max_score_change=float(np.max(np.abs(base-p))),full_ranking_changed=int(np.any(r0!=r,axis=1).sum()),
            first_changed=int((r0[:,0]!=r[:,0]).sum()),
            top3_set_changed=sum(set(a[:3]) != set(b[:3]) for a,b in zip(r0,r))))
    active = []
    for state, ids in ROUTES.items():
        js = [MODULE_IDS.index(m) for m in ids]
        active.append(dict(subnet=state,affected_query_samples=int(np.any(cache['unstable'][:,js]>0,axis=(1,2)).sum()),
                           affected_module_feature_entries=int((cache['unstable'][:,js]>0).sum())))
    table = pd.read_csv(run/'prepared/gap_persistence.csv')
    result = dict(status='passed',recomputed_records=len(all_rows),fold_records=len(folds),new_searches=0,
        selected_seed=winner['seed'],gate_passed=gate,development_evaluated=gate,test_read=False,
        independent_scalar_penalty_max_error=float(np.max(np.abs(scalar-cache['unstable']))),
        fixed_full_entry=fixed_replay,prediction_sets=predictions,score_effects=diagnostics,active_support=active,
        gap_records=len(table),stable_records=int((table.deletion_persistence==1).sum()),
        unstable_records=int((table.deletion_persistence<1).sum()),
        shared_evidence_01_08=True,all_original_input_and_code_hashes_match=True,
        archived_provenance=provenance)
    write_json(output/'verification.json',result)
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--parent',type=Path,required=True); p.add_argument('--study',type=Path,required=True)
    p.add_argument('--output',type=Path,help='New verification directory; never modifies the study archive')
    a = p.parse_args(); verify(a.root,a.parent,a.study,a.output)
