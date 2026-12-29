"""One three-seed sensitivity study conditional on the frozen support scorer."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle
import cma
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, write_json, write_jsonl, digest, load_training_cache
from spectrum_brb.inference.pooling import aggregate
from spectrum_brb.inference.support_gaps import corrected_logs, gap_penalties, GapPoolRuntime
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES
from spectrum_brb.optimization.gap_sensitivity import predict, evaluate
from spectrum_brb.optimization.pool_parameters import comparison_key
from spectrum_brb.evaluation.ranking import sample_metrics
from spectrum_brb.evaluation.chapters import ranked, paired, metrics


def training(root, parent):
    config = read_json(root/'configs/optimization.json')
    source = read_json(parent/'experiment/selection_freeze.json')['selected']
    cache = load_training_cache(root/'data/training_oof')
    with np.load(parent/'preflight_roundtrip/penalties.npz', allow_pickle=False) as data:
        penalty = data['penalty']
    cache['evidence'] = aggregate(corrected_logs(cache['logs'], penalty, source['eta']), cache['mask'], source['rho'])
    return config, source, cache


def replay(root, cache, theta, source, frame, gaps, development=False):
    expected, _ = predict(cache, theta)
    actual = np.zeros_like(expected)
    for fold in cache['temperatures']:
        model = root/'models/frozen' if development else root/f'models/training_folds/fold{fold}'
        with (model/'rf.pkl').open('rb') as handle: forest = pickle.load(handle)
        runtime = GapPoolRuntime(forest, read_json(model/'upstream.json'), read_json(model/'selected.json'),
                                 theta, source['rho'], source['eta'], gaps[fold])
        for i in np.flatnonzero(cache['fold'] == fold):
            result = runtime.predict(frame.loc[cache['rows'][i]['sample_id']].to_dict(), trace=True)
            actual[i] = [result['scores'].get(m, 0.) for m in MODULE_IDS]
            order = [MODULE_IDS[j] for j in np.argsort(-expected[i], kind='stable') if expected[i, j] > 0]
            assert result['ranking'] == order
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    return dict(n=len(actual), max_score_error=float(np.max(np.abs(actual-expected))), rankings_equal=True)


def development(root, parent, source):
    upstream = read_json(root/'models/frozen/upstream.json')
    selected = read_json(root/'models/frozen/selected.json')
    gaps = read_json(parent/'experiment/full_training_gap_model.json')
    features = pd.read_csv(root/'data/development/features.csv', float_precision='round_trip').set_index('sample_id')
    manifest = pd.read_csv(root/'data/development/manifest.csv')
    rows = manifest[manifest.fault_module_id.isin(MODULE_IDS)].copy()
    observations = features.loc[rows.sample_id].to_dict('records')
    logs, mask, penalty = gap_penalties(observations, upstream['module_model'], gaps)
    with (root/'models/frozen/rf.pkl').open('rb') as handle: forest = pickle.load(handle)
    cfg = read_json(root/'configs/optimization.json')
    runtime = GapPoolRuntime(forest, upstream, selected, cfg['x0'], source['rho'], source['eta'], gaps)
    weights = []
    for fields in observations:
        result = runtime.predict(fields)
        weights.append([sum(result['scores'].get(m, 0.) for m in ids) for ids in ROUTES.values()])
    cache = dict(evidence=aggregate(corrected_logs(logs, penalty, source['eta']), mask, source['rho']),
        weights=np.array(weights), fold=np.zeros(len(rows), int), temperatures={0:selected['temperatures']},
        truth=np.array([MODULE_IDS.index(m) for m in rows.fault_module_id]),
        rows=[dict(sample_id=r.sample_id, truth=r.fault_module_id, module_name=r.module_name) for r in rows.itertuples()])
    return cache, features, {0:gaps}


def summarize(out, scope, group, seed, cache, theta):
    p, local = predict(cache, theta)
    summary, entries, _ = sample_metrics(p, cache['truth'], cache['rows'], local)
    write_jsonl(out/f'{scope}_{group}_{seed}_predictions.jsonl', entries)
    return dict(scope=scope, group=group, seed=seed, **summary,
                Top1_percent=100*summary['Top1'], Top3_percent=100*summary['Top3']), entries


def run(root, parent, out):
    root, parent, out = root.resolve(), parent.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg, source, cache = training(root, parent)
    hits = [source['Top1_hits'], source['Top3_hits']]
    fixed = source['weighted_pool']+source['weighted_gap']
    initial = evaluate(cache, cfg['x0'][16:], cfg, hits, fixed)
    np.testing.assert_allclose(initial['objective'], source['objective'], atol=1e-14, rtol=0)
    p0, local0 = predict(cache, cfg['x0'])
    _, initial_rows, _ = sample_metrics(p0, cache['truth'], cache['rows'], local0)
    archived = read_jsonl(parent/f'experiment/predictions/training_GapLearned_{source["seed"]}_predictions.jsonl')
    by_id = {r['sample_id']:r for r in archived}
    for r in initial_rows:
        assert r['ranking'] == by_id[r['sample_id']]['ranking']
        np.testing.assert_allclose(r['probabilities'], by_id[r['sample_id']]['probabilities'], atol=1e-14, rtol=0)
    diagnostic = dict(n=len(initial_rows), Top1_hits=hits[0], Top3_hits=hits[1],
        local_failures=sum(not r['Top3'] and r['local_failure'] for r in initial_rows),
        cross_failures=sum(r['cross_failure'] for r in initial_rows),
        source_seed=source['seed'], archived_initial_regression=True,
        minimum_possible_raw_score=1/max(map(len, ROUTES.values())), floor=.005,
        derivation='pi=1/K, E>=1, gamma>0 implies raw>=1/K>.005; no floor activation',
        shared_01_08=True, evidence_min=float(cache['evidence'].min()), evidence_max=float(cache['evidence'].max()))
    write_json(out/'training_diagnosis.json', diagnostic)
    inputs = [root/'configs/optimization.json', root/'data/training_oof/cache.npz',
              root/'data/training_oof/rows.jsonl', root/'data/training_oof/isolation.json',
              parent/'experiment/selection_freeze.json', parent/'preflight_roundtrip/penalties.npz',
              root/'docs/gap_sensitivity_protocol.md']
    inputs += list((root/'models/training_folds').rglob('*'))
    inputs += list((parent/'preflight_roundtrip').glob('fold*_gaps.json'))
    protocol = dict(utc=datetime.now(timezone.utc).isoformat(), parent_training_selection=source,
        config=cfg, initial_gamma=cfg['x0'][16:], initial_hits=hits, fixed_regularizer=fixed,
        dimensions=3, bounds=[.1,5.], sigma=.3, CMA_stds=[1.]*3, marginal_std=[.3]*3,
        generations=80, population=12, seeds=cfg['seeds'], candidates_per_seed=960,
        selection='feasibility against the frozen support initial; normalized deficit; J; evaluation index',
        cross_seed='training J; ascending seed',
        projection='evaluate clipped gamma; tell raw coordinates and ordinal ranks',
        development_gate='feasible; strictly lower J; at least one increased training hit count',
        input_hashes={str(p.relative_to(root)):digest(p) for p in inputs if p.is_file()},
        code_hashes={str(p.relative_to(root)):digest(p) for p in list((root/'src').rglob('*.py'))+[Path(__file__)]},
        cma_version=cma.__version__, development_read=False, test_read=False)
    write_json(out/'protocol.json', protocol)
    winners = []
    for seed in cfg['seeds']:
        folder = out/'runs'/str(seed); folder.mkdir(parents=True)
        es = cma.CMAEvolutionStrategy(cfg['x0'][16:], .3, dict(seed=seed, popsize=12, CMA_stds=[1.]*3,
            CMA_diagonal=True, verbose=-9, verb_log=0, verb_disp=0, maxiter=80))
        np.testing.assert_allclose(es.stds, .3, atol=1e-12, rtol=0)
        records, updates, best = [], [], None
        def measure(raw, generation):
            nonlocal best
            row = dict(seed=seed, generation=generation, evaluation=len(records),
                       **evaluate(cache, raw, cfg, hits, fixed))
            if best is None or comparison_key(row) < comparison_key(best): best = dict(row)
            row.update(selected_evaluation=best['evaluation'], selected_objective=best['objective'])
            records.append(row)
            return row
        measure(cfg['x0'][16:], 0)
        for generation in range(1, 81):
            samples = es.ask(); batch = [measure(raw, generation) for raw in samples]
            order = sorted(range(12), key=lambda i:comparison_key(batch[i])); ranks = [0]*12
            for rank, i in enumerate(order): ranks[i] = rank
            for row, rank in zip(batch, ranks): row['solver_rank'] = rank
            before, sigma = es.mean.copy(), float(es.sigma)
            es.tell(samples, ranks)
            updates.append(dict(generation=generation, raw_tell=samples, solver_ranks=ranks,
                mean_before=before, mean_after=es.mean.copy(), sigma_before=sigma, sigma_after=float(es.sigma),
                population_mean_objective=float(np.mean([r['objective'] for r in batch])),
                sample_min_objective=min(r['objective'] for r in batch),
                selected_objective=best['objective'], selected_evaluation=best['evaluation']))
        best['projection_rate'] = float(np.mean([r['projected'] for r in records[1:]]))
        write_jsonl(folder/'candidates.jsonl', records); write_jsonl(folder/'search_updates.jsonl', updates)
        write_json(folder/'selected.json', best); winners.append(best)
        print('Completed', seed, best['evaluation'], best['Top1_hits'], best['Top3_hits'], flush=True)
    winner = min(winners, key=lambda r:(r['objective'], r['seed']))
    gate = winner['feasible'] and winner['objective'] < initial['objective'] and (
        winner['Top1_hits'] > hits[0] or winner['Top3_hits'] > hits[1])
    write_json(out/'selection_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), selected=winner,
        rho=source['rho'], eta=source['eta'], gate_passed=gate, protocol_sha256=digest(out/'protocol.json'),
        selected_file_sha256=digest(out/f'runs/{winner["seed"]}/selected.json'), development_read=False, test_read=False))
    pred = out/'predictions'; pred.mkdir()
    performance, folds = [], []
    for group, seed, theta in [('SupportInitial',0,cfg['x0'])]+[('Sensitivity',r['seed'],r['theta']) for r in winners]:
        row, entries = summarize(pred, 'training', group, seed, cache, theta); performance.append(row)
        frame = ranked(pd.DataFrame(entries)); frame['fold'] = cache['fold']
        for fold, part in frame.groupby('fold'): folds.append(dict(group=group, seed=seed, fold=fold, **metrics(part)))
    train_features = pd.read_csv(root/'data/training/features.csv', float_precision='round_trip').set_index('sample_id')
    gaps = {f:read_json(parent/f'preflight_roundtrip/fold{f}_gaps.json') for f in range(3)}
    write_json(out/'selected_training_full_entry.json', replay(root,cache,winner['theta'],source,train_features,gaps))
    if gate:
        dev, features, gaps = development(root,parent,source)
        # No seed or coordinate changes after this first development access.
        replays = {}
        old = read_jsonl(parent/f'experiment/predictions/development_GapLearned_{source["seed"]}_predictions.jsonl')
        p, local = predict(dev,cfg['x0']); _, recounted, _ = sample_metrics(p,dev['truth'],dev['rows'],local)
        index = {r['sample_id']:r for r in old}
        assert all(r['ranking'] == index[r['sample_id']]['ranking'] for r in recounted)
        write_jsonl(pred/'development_SupportInitial_0_predictions.jsonl',old)
        baseline_summary = pd.read_csv(parent/'experiment/performance.csv')
        row = baseline_summary[(baseline_summary.scope=='development') & (baseline_summary.group=='GapLearned') &
                               (baseline_summary.seed==source['seed'])].iloc[0].to_dict()
        row.update(group='SupportInitial',seed=0);performance.append(row)
        for r in winners:
            replays[str(r['seed'])] = replay(root,dev,r['theta'],source,features,gaps,development=True)
            row, entries = summarize(pred,'development','Sensitivity',r['seed'],dev,r['theta']);performance.append(row)
        write_json(out/'development_full_entry.json',replays)
    pd.DataFrame(performance).to_csv(out/'performance.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'fold_metrics.csv',index=False)
    individual, pairs, groups = [], [], []
    for scope in ('training','development'):
        initial_path = pred/f'{scope}_SupportInitial_0_predictions.jsonl'
        if not initial_path.exists(): continue
        base = ranked(pd.DataFrame(read_jsonl(initial_path)))
        for r in winners:
            seed = r['seed']; other = ranked(pd.DataFrame(read_jsonl(pred/f'{scope}_Sensitivity_{seed}_predictions.jsonl')))
            pairs += [dict(scope=scope,seed=seed,**x) for x in paired(base,other,'Sensitivity')]
            for kind,column in [('module','truth'),('subnet','true_state')]:
                for value, part in other.groupby(column):
                    groups += [dict(scope=scope,seed=seed,kind=kind,value=value,**x)
                               for x in paired(base[base[column]==value],part,'Sensitivity')]
            b = base.set_index('sample_id')
            for x in other.itertuples():
                old = b.loc[x.sample_id]
                individual.append(dict(scope=scope,seed=seed,sample_id=x.sample_id,truth=x.truth,
                    initial_top1=bool(old.hit1),new_top1=x.hit1,initial_top3=bool(old.hit3),new_top3=x.hit3,
                    initial_local_rank=int(old.local_rank),new_local_rank=x.local_rank,
                    initial_cross_failure=bool(old.cross_failure),new_cross_failure=x.cross_failure))
                assert old.local_rank == x.local_rank
    for name, records in [('paired_samples',individual),('paired_metrics',pairs),('grouped_pairs',groups)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    write_json(out/'completion.json',dict(searches=3,new_candidates=2880,selected_seed=winner['seed'],
        development_evaluated=gate,test_read=False,generator_changed=False,formal_model_replaced=False))
    print(pd.DataFrame(performance)[['scope','group','seed','Top1_percent','Top3_percent','MRR']].to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.root,a.parent,a.out)
