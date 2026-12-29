"""Single frozen three-seed reliability experiment; development behind a gate."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle
import cma
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json, read_jsonl, write_json, write_jsonl, digest, load_training_cache
from spectrum_brb.inference.gap_reliability import fit_reliability, reliability_arrays, ReliabilityPoolRuntime
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES
from spectrum_brb.optimization.gap_reliability import predict, evaluate
from spectrum_brb.optimization.pool_parameters import comparison_key
from spectrum_brb.evaluation.ranking import sample_metrics
from spectrum_brb.evaluation.chapters import ranked, paired, metrics


def training(root, parent, prepared=None):
    cfg = read_json(root/'configs/optimization.json')
    source = read_json(parent/'experiment/selection_freeze.json')['selected']
    cache = load_training_cache(root/'data/training_oof')
    features = pd.read_csv(root/'data/training/features.csv', float_precision='round_trip').set_index('sample_id')
    frame = pd.read_csv(root/'data/training/manifest.csv').set_index('sample_id').join(features, validate='one_to_one')
    references, isolation, records = {}, [], []
    cache['penalty'] = np.zeros_like(cache['logs']); cache['unstable'] = np.zeros_like(cache['logs'])
    for partition in read_json(root/'data/training_oof/isolation.json'):
        fold = partition['fold']; fit = frame.loc[partition['fit_ids']]
        assert not (set(partition['fit_ids']) & set(partition['holdout_ids']))
        model = read_json(root/f'models/training_folds/fold{fold}/upstream.json')['module_model']
        gaps = read_json(parent/f'preflight_roundtrip/fold{fold}_gaps.json')
        reference = fit_reliability(fit, model, gaps)
        references[fold] = reference
        ix = np.flatnonzero(cache['fold'] == fold)
        ids = [cache['rows'][i]['sample_id'] for i in ix]
        assert set(ids).issubset(partition['holdout_ids']) and not set(ids).intersection(fit.index)
        logs, mask, penalty, unstable = reliability_arrays(features.loc[ids].to_dict('records'), model, reference)
        np.testing.assert_allclose(logs, cache['logs'][ix], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(mask, cache['mask'])
        cache['penalty'][ix] = penalty; cache['unstable'][ix] = unstable
        isolation.append(dict(fold=fold, fit_ids=list(fit.index), holdout_ids=partition['holdout_ids'],
                              query_ids=ids, intersections=[], model=f'models/training_folds/fold{fold}'))
        for mid, refs in reference['profiles'].items():
            for feature, ref in refs.items():
                for (low, high), persistence in zip(ref['gaps'], ref['persistence']):
                    records.append(dict(fold=fold, module=mid, feature=feature, low=low, high=high,
                                        n=ref['training_n'], deletion_persistence=persistence))
        if prepared is not None: write_json(prepared/f'fold{fold}_reliability.json', reference)
    with np.load(parent/'preflight_roundtrip/penalties.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(cache['penalty'], data['penalty'])
    if prepared is not None:
        write_json(prepared/'isolation.json', isolation)
        pd.DataFrame(records).to_csv(prepared/'gap_persistence.csv', index=False)
        np.savez_compressed(prepared/'arrays.npz', penalty=cache['penalty'], unstable=cache['unstable'])
    return cfg, source, cache, features, references


def replay(root, cache, kappa, source, theta, features, references, development=False):
    expected, _ = predict(cache, kappa, source, theta)
    actual = np.zeros_like(expected)
    for fold in cache['temperatures']:
        folder = root/'models/frozen' if development else root/f'models/training_folds/fold{fold}'
        with (folder/'rf.pkl').open('rb') as handle: forest = pickle.load(handle)
        runtime = ReliabilityPoolRuntime(forest, read_json(folder/'upstream.json'), read_json(folder/'selected.json'),
                                         theta, source['rho'], source['eta'], references[fold], kappa)
        for i in np.flatnonzero(cache['fold'] == fold):
            result = runtime.predict(features.loc[cache['rows'][i]['sample_id']].to_dict(), trace=True)
            actual[i] = [result['scores'].get(m, 0.) for m in MODULE_IDS]
            order = [MODULE_IDS[j] for j in np.argsort(-expected[i], kind='stable') if expected[i, j] > 0]
            assert result['ranking'] == order
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    return dict(n=len(actual), max_score_error=float(np.max(np.abs(actual-expected))), rankings_equal=True)


def save_predictions(out, scope, group, seed, cache, kappa, source, theta):
    p, local = predict(cache, kappa, source, theta)
    summary, rows, _ = sample_metrics(p, cache['truth'], cache['rows'], local)
    write_jsonl(out/f'{scope}_{group}_{seed}_predictions.jsonl', rows)
    return dict(scope=scope, group=group, seed=seed, **summary,
                Top1_percent=100*summary['Top1'], Top3_percent=100*summary['Top3']), rows


def stage(row):
    if row.hit3: return 'hit'
    if row.route_excluded: return 'route_excluded'
    return 'within_route' if row.local_failure else 'cross_path'


def paired_tables(out):
    individual, pairs, grouped = [], [], []
    for scope in ('training', 'development'):
        base_path = out/'predictions'/f'{scope}_SupportInitial_0_predictions.jsonl'
        if not base_path.exists(): continue
        base = ranked(pd.DataFrame(read_jsonl(base_path)))
        baseline = ranked(pd.DataFrame(read_jsonl(out/'predictions'/f'{scope}_Chapter3_0_predictions.jsonl')))
        for path in sorted((out/'predictions').glob(f'{scope}_*_predictions.jsonl')):
            group, seed = path.stem.split('_')[1:3]
            if group in ('SupportInitial', 'Chapter3'): continue
            other = ranked(pd.DataFrame(read_jsonl(path)))
            for label, before in [('SupportInitial', base), ('Chapter3', baseline)]:
                meta = dict(scope=scope, group=group, seed=int(seed), baseline=label)
                pairs += [dict(**meta, **r) for r in paired(before, other, group)]
                for kind, column in [('module', 'truth'), ('subnet', 'true_state')]:
                    for value, part in other.groupby(column):
                        grouped += [dict(**meta, kind=kind, value=value, **r)
                                    for r in paired(before[before[column] == value], part, group)]
                b = before.set_index('sample_id')
                for x in other.itertuples():
                    old = b.loc[x.sample_id]
                    individual.append(dict(**meta, sample_id=x.sample_id, truth=x.truth, subnet=x.true_state,
                        initial_top1=bool(old.hit1), new_top1=x.hit1, initial_top3=bool(old.hit3), new_top3=x.hit3,
                        initial_rank=int(old['rank']), new_rank=x.rank, initial_local_rank=int(old.local_rank),
                        new_local_rank=x.local_rank, initial_stage=stage(old), new_stage=stage(x),
                        first_changed=old.ranking[:1] != x.ranking[:1],
                        top3_set_changed=set(old.ranking[:3]) != set(x.ranking[:3])))
    for name, rows in [('paired_samples', individual), ('paired_metrics', pairs), ('grouped_pairs', grouped)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'), index=False)
    df = pd.DataFrame(individual)
    df.groupby(['scope','group','seed','baseline','initial_stage','new_stage']).size().reset_index(name='n').to_csv(
        out/'stage_transitions.csv', index=False)


def run(root, parent, out):
    root, parent, out = root.resolve(), parent.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prepared = out/'prepared'; prepared.mkdir()
    cfg, source, cache, features, references = training(root, parent, prepared)
    assert cfg['seeds'] == [20261103, 20261104, 20261105]
    assert [source['Top1_hits'], source['Top3_hits']] == [294, 406] and source['seed'] == 20261105
    initial = evaluate(cache, np.zeros(3), cfg, source)
    np.testing.assert_allclose(initial['objective'], source['objective'], atol=1e-14, rtol=0)
    p0, local0 = predict(cache, [0]*3, source, cfg['x0'])
    _, rows, _ = sample_metrics(p0, cache['truth'], cache['rows'], local0)
    archived = {r['sample_id']:r for r in read_jsonl(parent/f'experiment/predictions/training_GapLearned_{source["seed"]}_predictions.jsonl')}
    for r in rows:
        assert r['ranking'] == archived[r['sample_id']]['ranking']
        np.testing.assert_allclose(r['probabilities'], archived[r['sample_id']]['probabilities'], atol=1e-14, rtol=0)
    regression = {name:replay(root, cache, z, source, cfg['x0'], features, references)
                  for name, z in [('initial',[0]*3), ('fixed',[1]*3)]}
    regression['archived_zero_coordinate_match'] = True
    write_json(out/'preflight.json', regression)
    inputs = [root/'configs/optimization.json', root/'docs/support_reliability_next_step.md',
              parent/'experiment/selection_freeze.json', parent/'preflight_roundtrip/penalties.npz']
    for folder in [root/'data/training', root/'data/training_oof', root/'models/training_folds']:
        inputs += [p for p in folder.rglob('*') if p.is_file()]
    inputs += list((parent/'preflight_roundtrip').glob('fold*_gaps.json'))
    protocol = dict(utc=datetime.now(timezone.utc).isoformat(), source=source, config=cfg,
        formula='log_mu = original_log_mu - eta_s * (G - kappa_s * sum_g((1-c_g)*G_g))',
        persistence='Delete one reference at a time, freeze interval/scale, detect with original rules, count midpoint survival',
        dimensions=3, initial=[0.]*3, fixed_control=[1.]*3, bounds=[0.,1.],
        objective='Original J + frozen rho/eta regularizers + .001*mean(kappa^2)',
        initial_hits=[294,406], selection='feasibility; normalized deficit; J; evaluation index',
        cross_seed='training J; ascending seed', generations=80, population=12, candidates_per_seed=960,
        seeds=cfg['seeds'], sigma=.3, CMA_stds=[1/3]*3, marginal_std=[.1]*3, CMA_diagonal=True,
        projection='evaluate clipped kappa; tell raw samples and ordinal ranks',
        development_gate='feasible, strictly lower J, and at least one increased training hit count',
        development_evaluation='One frozen batch: fixed kappa=1 and all three training-selected configurations; no reselection',
        interpretation='Reference deletion stability is not calibrated correctness probability or expert belief',
        upstream='Reuse verified legal three-fold OOF; not a new nested evaluation; no RF/reference/temperature refitting',
        input_hashes={str(p.relative_to(root)):digest(p) for p in inputs},
        prepared_hashes={p.name:digest(p) for p in prepared.iterdir() if p.is_file()},
        code_hashes={str(p.relative_to(root)):digest(p) for p in list((root/'src').rglob('*.py'))+[Path(__file__)]},
        cma_version=cma.__version__, development_read=False, test_read=False)
    write_json(out/'protocol.json', protocol)
    winners = []
    for seed in cfg['seeds']:
        folder = out/'runs'/str(seed); folder.mkdir(parents=True)
        es = cma.CMAEvolutionStrategy(np.zeros(3), .3, dict(seed=seed, popsize=12, CMA_stds=[1/3]*3,
            CMA_diagonal=True, verbose=-9, verb_log=0, verb_disp=0, maxiter=80))
        np.testing.assert_allclose(es.stds, .1, atol=1e-12, rtol=0)
        records, updates, best = [], [], None
        def measure(raw, generation):
            nonlocal best
            row = dict(seed=seed, generation=generation, evaluation=len(records), **evaluate(cache, raw, cfg, source))
            if best is None or comparison_key(row) < comparison_key(best): best = dict(row)
            row.update(selected_evaluation=best['evaluation'], selected_objective=best['objective'])
            records.append(row)
            return row
        measure(np.zeros(3), 0)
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
        winner['Top1_hits'] > source['Top1_hits'] or winner['Top3_hits'] > source['Top3_hits'])
    write_json(out/'selection_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), selected=winner,
        rho=source['rho'], eta=source['eta'], gate_passed=gate, protocol_sha256=digest(out/'protocol.json'),
        selected_file_sha256=digest(out/f'runs/{winner["seed"]}/selected.json'), development_read=False, test_read=False))
    configs = [('SupportInitial',0,[0]*3), ('FixedReliability',0,[1]*3)]
    configs += [('Reliability',r['seed'],r['kappa']) for r in winners]
    pred = out/'predictions'; pred.mkdir()
    performance, folds, selected_replays = [], [], {}
    for group, seed, kappa in configs:
        row, entries = save_predictions(pred,'training',group,seed,cache,kappa,source,cfg['x0']); performance.append(row)
        frame = ranked(pd.DataFrame(entries)); frame['fold'] = cache['fold']
        for fold, part in frame.groupby('fold'): folds.append(dict(group=group,seed=seed,fold=fold,**metrics(part)))
        if group == 'Reliability':
            selected_replays[str(seed)] = replay(root,cache,kappa,source,cfg['x0'],features,references)
    write_json(out/'selected_training_full_entry.json', selected_replays)
    write_jsonl(pred/'training_Chapter3_0_predictions.jsonl', read_jsonl(parent/'experiment/predictions/training_Baseline_0_predictions.jsonl'))
    if gate:
        # The only development-data access is after the immutable training freeze.
        write_json(out/'development_access.json', dict(utc=datetime.now(timezone.utc).isoformat(),
            freeze_sha256=digest(out/'selection_freeze.json'), gate_passed=True))
        from scripts.validation.run_gap_sensitivity import development
        dev, dev_features, gaps = development(root,parent,source)
        manifest = pd.read_csv(root/'data/training/manifest.csv').set_index('sample_id')
        train_frame = manifest.join(features, validate='one_to_one')
        model = read_json(root/'models/frozen/upstream.json')['module_model']
        reference = fit_reliability(train_frame,model,gaps[0])
        write_json(out/'full_training_reliability.json', reference)
        observations = dev_features.loc[[r['sample_id'] for r in dev['rows']]].to_dict('records')
        dev['logs'],dev['mask'],dev['penalty'],dev['unstable'] = reliability_arrays(observations,model,reference)
        replays = {}
        for group, seed, kappa in configs:
            row, entries = save_predictions(pred,'development',group,seed,dev,kappa,source,cfg['x0']); performance.append(row)
            replays[f'{group}/{seed}'] = replay(root,dev,kappa,source,cfg['x0'],dev_features,{0:reference},development=True)
            if group == 'SupportInitial':
                old = {r['sample_id']:r for r in read_jsonl(parent/f'experiment/predictions/development_GapLearned_{source["seed"]}_predictions.jsonl')}
                for r in entries:
                    assert r['ranking'] == old[r['sample_id']]['ranking']
                    np.testing.assert_allclose(r['probabilities'],old[r['sample_id']]['probabilities'],atol=1e-14,rtol=0)
        write_json(out/'development_full_entry.json',replays)
        write_jsonl(pred/'development_Chapter3_0_predictions.jsonl',read_jsonl(parent/'experiment/predictions/development_Baseline_0_predictions.jsonl'))
    pd.DataFrame(performance).to_csv(out/'performance.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'fold_metrics.csv',index=False)
    paired_tables(out)
    write_json(out/'completion.json',dict(searches=3,new_candidates=2880,selected_seed=winner['seed'],
        development_evaluated=gate,test_read=False,generator_changed=False,formal_model_replaced=False))
    print(pd.DataFrame(performance)[['scope','group','seed','Top1_percent','Top3_percent','MRR']].to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--parent',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a = p.parse_args(); run(a.root,a.parent,a.out)
