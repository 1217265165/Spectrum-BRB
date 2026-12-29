"""One frozen power-mean study. No feature/model fitting or development selection."""
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import sys
import pickle
import shutil
import difflib
import numpy as np
import pandas as pd
import cma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import run_sa16_rule_pcma as io
from tools.run_sa16_rule_blend import group_pairs
from tools.run_sa16_top3_objective import sample_metrics
from BRB.sa16_power_pool import log_memberships, aggregate, PowerPoolRuntime, GROUPS
from BRB.sa16_ch4 import pack, expand, project, objective, batch_predict, rankings
from BRB.sa16_ch4_runtime import SA16Chapter4Runtime
from BRB.sa16_system_repair import observation

CONTROL = ROOT/'Output/sa16_rule_blend_20261213_092543'
ARMS = ['PoolOnly', 'JointPool']
DEV_ALLOWED = False
PENALTY = .001


def guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    p = os.fsdecode(args[0]).replace('\\', '/').lower()
    name = Path(p).name
    if name in ['features_test.csv', 'test_manifest.csv', 'formal_sample_manifest.csv', 'formal_curves.npz'] or '/predictions/test' in p:
        raise PermissionError('Reserved test remains sealed')
    if not DEV_ALLOWED and (name in ['features_validation.csv', 'validation_manifest.csv'] or name.startswith('development_')):
        raise PermissionError('No development access before selection freeze')


def cache_read(out):
    cache = dict(np.load(out/'training_cache.npz'))
    cache.update(rows=io.jl(out/'training_rows.jsonl'),
        temperatures={int(k): v for k, v in io.readj(out/'temperatures.json').items()})
    return cache


def verify_sources(out, protocol):
    for name, expected in protocol['source_hashes'].items():
        source = Path(name)
        if source.resolve() == Path(__file__).resolve() and io.sha(source) != expected:
            archived = out/source.name
            assert io.sha(archived) == expected
            io.dump(out/'replay_io_fix.json', dict(
                original_sha256=expected, corrected_sha256=io.sha(source),
                reason='Replay-only I/O fixes: frozen configs are embedded dictionaries, and manifest column is module_name. Initial finish stopped before any development inference. No search or selection was repeated.',
                development_feature_read_attempts=2, completed_development_evaluations=1,
                diff=''.join(difflib.unified_diff(archived.read_text(encoding='utf-8').splitlines(True),
                    source.read_text(encoding='utf-8').splitlines(True), fromfile='training_frozen_runner', tofile='replay_fixed_runner'))))
            shutil.copy2(source, out/'run_sa16_power_pool_replay_fixed.py')
        else:
            assert io.sha(source) == expected


def predict(cache, theta, rho):
    evidence = aggregate(cache['logs'], cache['mask'], rho)
    p = np.zeros((len(evidence), 16))
    local = np.zeros_like(p)
    for f in sorted(set(cache['fold'])):
        ix = np.flatnonzero(cache['fold'] == f)
        p[ix], local[ix], _ = batch_predict(evidence[ix], cache['weights'][ix], theta, cache['temperatures'][int(f)])
    return p, local


def evaluate(cache, theta, rho, cfg):
    p, _ = predict(cache, theta, rho)
    m = objective(p, cache['truth'], theta, cfg['x0'], **cfg['coefficients']['Full'])
    original = m['objective']
    regularizer = float(np.mean(np.square(rho)))
    n1, n3 = round(m['Top1']*len(p)), round(m['Top3']*len(p))
    deficit = (max(0, 278-n1)+max(0, 395-n3))/len(p)
    m.update(original_objective=original, R_pool=regularizer, weighted_pool=PENALTY*regularizer,
        objective=original+PENALTY*regularizer, Top1_hits=n1, Top3_hits=n3,
        feasible=deficit == 0, normalized_deficit=deficit)
    return m


def prepare():
    out = ROOT/'Output'/('sa16_power_pool_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    cfg = io.readj(CONTROL/'protocol.json')['source_config']
    sources = [Path(__file__), ROOT/'BRB/sa16_power_pool.py', ROOT/'tests/test_sa16_power_pool.py',
        ROOT/'BRB/sa16_ch4.py', ROOT/'BRB/sa16_ch4_runtime.py', ROOT/'BRB/sa16_adapter.py',
        ROOT/'BRB/sa16_response_score_dev.py', ROOT/'BRB/sa16_route_revision.py',
        io.OLD/'features_train.csv', io.DATA/'train_manifest.csv', io.FOLDS/'outer_assignments.csv',
        CONTROL/'oof_cache.npz', CONTROL/'oof_index.csv', CONTROL/'fold_temperatures.json', CONTROL/'protocol.json']
    for f in range(3):
        sources += [io.FOLDS/f'fold{f}'/n for n in ['rf.pkl', 'upstream.json', 'selected.json']]
    for s in cfg['seeds']:
        sources += [CONTROL/'runs'/f'OriginalPCMA_{s}'/n for n in ['selected.json', 'candidates.jsonl', 'initial_scale.json']]
    protocol = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), source_config=cfg,
        primary='PoolOnly: learn three route-shared aggregation coordinates. Freeze priors and sensitivities at Chapter 3 initial values.',
        secondary='JointPool: original 18 coordinates plus the same three aggregation coordinates. Not promoted to primary by development results.',
        fixed_controls=['Baseline: rho=0', 'FixedGeometric: rho=1, original theta', 'Archived OriginalPCMA: original theta learning, rho=0'],
        hypothesis='Arithmetic averaging can compensate a contradictory feature with several compatible ones; a generalized mean changes this compensation without changing memberships.',
        formula='mu_mj=exp(-.5 min(d_mj,40)^2); p_r=1-rho_r; E_m=1+3 (mean_j mu_mj^p_r)^(1/p_r). p=0 uses exp(mean log mu); rho=0 exactly original arithmetic.',
        differences='Not group-weighted arithmetic averaging, not membership-shape calibration, not covariance distances, not an ER-belief blend or neighbor residual. All original per-feature memberships and ranges remain unchanged.',
        source_constraints='Original route/feature applicability and alpha01=alpha08 with identical 01/08 evidence. No new expert rules.',
        researcher_settings=dict(rho_bounds=[0, 1], rho_initial=[0, 0, 0], rho_marginal_std=[.1]*3,
                                 rho_penalty=PENALTY, no_expert_calibration_claim=True),
        frozen='RF, knowledge, references, feature set, gates, route weights, local temperatures, floor, mapping and ID ties; no first-rank lock or reranking.',
        objective='J_total=J_original+.001 mean(rho^2); original risk/rank/prior/sensitivity coefficients and centers unchanged.',
        compare='OOF Top1>=278 and Top3>=395 feasible; feasible minimum J_total; infeasible normalized sum of hit deficits then J_total; earliest evaluation ties; initial included, strict J improvement to update; cross-seed minimum J then seed.',
        sampling='Original sigma=.3 and original coordinate scales; new CMA_stds=1/3 gives marginal SD=.1, not .03. Diagonal CMA; raw coordinates plus ordinal ranks to tell; projected coordinates to inference.',
        projection='rho clipped [0,1]; original independent coordinates clipped [.1,5] then binding expanded. Record both sides and solver feedback.',
        budget=dict(arms=ARMS, seeds=cfg['seeds'], generations=80, population=12, new_per_run=960, total_new=5760),
        baseline_gate='480 canonical OOF distributions, rankings, active sets and output status must match frozen baseline before search.',
        validation='Freeze all six selections and per-arm training-selected seed before reading development. Evaluate all seeds plus fixed controls once. Challenge Top1>=155 and Top3>=217, never a selection criterion.',
        isolation='Reuse same three training folds and fold-fitted references/upstream. No new fitting. OOF is training selection, not external validation.',
        stopping='One predeclared comparison; no added pooling bounds/orders/targets/seeds/budget after outcomes. No test, Word or formal baseline changes.',
        source_hashes={str(p): io.sha(p) for p in sources})
    io.dump(out/'protocol.json', protocol)
    io.dump(out/'protocol_hash.json', dict(sha256=io.sha(out/'protocol.json')))
    for p in [Path(__file__), ROOT/'BRB/sa16_power_pool.py', ROOT/'tests/test_sa16_power_pool.py']:
        shutil.copy2(p, out/p.name)
    print('PROTOCOL_FROZEN', out, flush=True)
    train = pd.read_csv(io.DATA/'train_manifest.csv').merge(pd.read_csv(io.OLD/'features_train.csv', float_precision='round_trip'), on='sample_id', validate='one_to_one')
    assert len(train) == 600 and set(train.split) == {'train'}
    frame = train.set_index('sample_id')
    assign = pd.read_csv(io.FOLDS/'outer_assignments.csv')
    old = dict(np.load(CONTROL/'oof_cache.npz'))
    rows = pd.read_csv(CONTROL/'oof_index.csv').to_dict('records')
    cache = dict(truth=old['truth'], fold=old['fold'], weights=old['weights'], rows=rows,
        temperatures={int(k): v for k, v in io.readj(CONTROL/'fold_temperatures.json').items()})
    logs = np.zeros((480, 16, 9))
    replays, checks, isolation = [], [], []
    center = np.array(cfg['x0'])
    for f in range(3):
        folder = io.FOLDS/f'fold{f}'
        up, sel = io.readj(folder/'upstream.json'), io.readj(folder/'selected.json')
        forest = pickle.loads((folder/'rf.pkl').read_bytes())
        ix = np.flatnonzero(cache['fold'] == f)
        held = set(assign[assign.holdout_fold == f].sample_id)
        fitted = set(train.sample_id)-held
        assert set(rows[i]['sample_id'] for i in ix) <= held and not fitted & held
        isolation.append(dict(fold=f, fit_ids=sorted(fitted), held_ids=sorted(held), intersection=[],
            model_source=str(folder), model_hashes={n: io.sha(folder/n) for n in ['rf.pkl', 'upstream.json', 'selected.json']},
            provenance='Reuse previously audited fold-fitted model; partition intersection rechecked, no refitting.'))
        observed = [observation(frame.loc[rows[i]['sample_id']].to_dict()) for i in ix]
        a, mask = log_memberships(observed, up['module_model'])
        logs[ix] = a
        if 'mask' in cache:
            np.testing.assert_array_equal(cache['mask'], mask)
        cache['mask'] = mask
        base = SA16Chapter4Runtime(forest, up, sel, center)
        new = PowerPoolRuntime(forest, up, sel, center, [0]*3)
        for i, obs in zip(ix, observed):
            b, n = base.predict(obs, True), new.predict(obs, True)
            error = max(abs(b['scores'][m]-n['scores'][m]) for m in io.MODULE_IDS)
            assert error < 1e-12 and b['ranking'] == n['ranking'] and b['status'] == n['status']
            assert b['trace']['active_routes'] == n['trace']['active_routes']
            np.testing.assert_allclose([b['trace']['effective_weights'].get(s, 0) for s in io.ROUTES], cache['weights'][i], atol=1e-12, rtol=0)
            checks.append(dict(sample_id=rows[i]['sample_id'], max_error=error, equal_rank=True, equal_status=True, equal_active=True))
            replays.append(dict(index=int(i), **rows[i], **n))
    cache['logs'] = logs
    np.testing.assert_allclose(aggregate(logs, cache['mask'], [0]*3), old['original'], atol=1e-14, rtol=0)
    p, local = predict(cache, center, [0]*3)
    baseline, predictions, _ = sample_metrics(p, cache['truth'], rows, local)
    assert (baseline['Top1_hits'], baseline['Top3_hits']) == (278, 395)
    io.dump(out/'initial_training.json', evaluate(cache, center, [0]*3, cfg))
    io.jsonl(out/'initial_training_predictions.jsonl', predictions)
    io.jsonl(out/'initial_full_entry.jsonl', sorted(replays, key=lambda r: r['index']))
    io.csv(out/'initial_regression.csv', checks)
    io.dump(out/'isolation.json', isolation)
    io.jsonl(out/'training_rows.jsonl', rows)
    io.dump(out/'temperatures.json', cache['temperatures'])
    np.savez_compressed(out/'training_cache.npz', **{k: cache[k] for k in ['logs', 'mask', 'weights', 'truth', 'fold']})
    diagnostics = []
    for i, row in enumerate(predictions):
        y = cache['truth'][i]
        g = next(g for g, ids in enumerate(GROUPS) if y in ids)
        ids = GROUPS[g]
        competitors = sorted((j for j in ids if j != y), key=lambda j: (-local[i, j], j))
        rival = competitors[0]
        v = np.exp(logs[i, rival, cache['mask'][rival]])
        truev = np.exp(logs[i, y, cache['mask'][y]])
        diagnostics.append(dict(sample_id=row['sample_id'], truth=row['truth'], rival=io.MODULE_IDS[rival],
            baseline_local_rank=row['local_rank'], rival_mean=float(v.mean()), rival_min=float(v.min()),
            true_mean=float(truev.mean()), true_min=float(truev.min()),
            compensation_pattern=bool(v.mean()>.85 and v.min()<.5),
            exact_all_one_rival=bool(np.all(v == 1)), exact_all_one_true=bool(np.all(truev == 1))))
    io.csv(out/'training_evidence_diagnostic.csv', diagnostics)
    io.dump(out/'diagnostic_summary.json', dict(n=480, compensation_pattern=sum(r['compensation_pattern'] for r in diagnostics),
        limitation='Power means cannot distinguish modules with identical membership vectors; interval plateaus remain. Diagnostic thresholds are descriptive researcher choices, not used in online scoring.'))
    io.dump(out/'training_hashes.json', {n: io.sha(out/n) for n in ['training_cache.npz', 'training_rows.jsonl', 'temperatures.json', 'initial_training.json']})
    print('PREPARED', out, flush=True)


def search(out, arm, seed, cfg, cache):
    folder = out/'runs'/f'{arm}_{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    center = np.array(cfg['x0'])
    mean = np.zeros(3) if arm == 'PoolOnly' else np.r_[pack(center), np.zeros(3)]
    scales = [1/3]*3 if arm == 'PoolOnly' else list(cfg['CMA_stds'])+[1/3]*3
    es = cma.CMAEvolutionStrategy(mean, cfg['sigma0'], dict(seed=seed, popsize=12, CMA_stds=scales,
        CMA_diagonal=cfg['CMA_diagonal'], verbose=-9, verb_disp=0, verb_log=0, maxiter=80))
    np.testing.assert_allclose(es.stds, cfg['sigma0']*np.array(scales), atol=1e-12, rtol=0)
    io.dump(folder/'initial_scale.json', dict(sigma=es.sigma, CMA_stds=scales, actual_marginal_std=np.asarray(es.stds).tolist()))
    records, updates = [], []
    best = None
    def calc(z, gen):
        nonlocal best
        theta = center.copy() if arm == 'PoolOnly' else project(z[:18])
        rho = np.clip(z[-3:], 0, 1)
        old_projected = arm == 'JointPool' and bool(np.any(expand(z[:18]) != theta))
        pool_projected = bool(np.any(z[-3:] != rho))
        row = dict(group=arm, seed=seed, generation=gen, evaluation=len(records), raw_coordinates=np.asarray(z).tolist(),
            theta=theta.tolist(), rho=rho.tolist(), old_projected=old_projected, pool_projected=pool_projected,
            projected=old_projected or pool_projected, **evaluate(cache, theta, rho, cfg))
        if best is None or io.compare_key(row) < io.compare_key(best):
            best = dict(row)
        row.update(selected_evaluation=best['evaluation'], selected_objective=best['objective'])
        records.append(row)
        return row
    initial = calc(mean, 0)
    for gen in range(1, 81):
        zs = es.ask()
        batch = [calc(z, gen) for z in zs]
        order = sorted(range(12), key=lambda i: io.compare_key(batch[i]))
        ranks = [0]*12
        for rank, i in enumerate(order):
            ranks[i] = rank
        for row, rank in zip(batch, ranks):
            row['solver_rank'] = rank
        before, sigma = es.mean.copy(), es.sigma
        es.tell(zs, ranks)
        updates.append(dict(generation=gen, raw_tell=[np.asarray(z).tolist() for z in zs], solver_ranks=ranks,
            mean_before=before.tolist(), mean_after=es.mean.tolist(), sigma_before=float(sigma), sigma_after=float(es.sigma),
            feasible_count=sum(r['feasible'] for r in batch), min_sampled_objective=min(r['objective'] for r in batch),
            selected_objective=best['objective'], selected_evaluation=best['evaluation'], initial_objective=initial['objective']))
    assert len(records) == 961 and best['feasible']
    assert best['evaluation'] == 0 or best['objective'] < initial['objective']
    best.update(projection_rate=sum(r['projected'] for r in records[1:])/960,
                pool_projection_rate=sum(r['pool_projected'] for r in records[1:])/960,
                old_projection_rate=sum(r['old_projected'] for r in records[1:])/960)
    io.jsonl(folder/'candidates.jsonl', records)
    io.jsonl(folder/'search_updates.jsonl', updates)
    io.dump(folder/'selected.json', best)
    io.dump(folder/'stop.json', dict(new_candidates=960, generations=80, reason='frozen_budget', advisory={str(k): str(v) for k,v in es.stop().items()}))
    print('RUN_FINISHED', arm, seed, best['evaluation'], best['Top1_hits'], best['Top3_hits'], flush=True)
    return best


def train(out):
    cfg = io.readj(out/'protocol.json')['source_config']
    cache = cache_read(out)
    wins = [search(out, arm, seed, cfg, cache) for arm in ARMS for seed in cfg['seeds']]
    selected = {arm: min((r for r in wins if r['group'] == arm), key=lambda r: (r['objective'], r['seed']))['seed'] for arm in ARMS}
    io.dump(out/'selection_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), primary='PoolOnly',
        selected_seeds=selected, development_read=False, parameters={str(p.relative_to(out)): io.sha(p) for p in sorted((out/'runs').glob('*/selected.json'))}))
    io.csv(out/'training_runs.csv', [{k: v for k,v in r.items() if k not in ['raw_coordinates', 'theta', 'rho']} for r in wins])
    print('SELECTION_FROZEN', selected, flush=True)


def finish(out):
    global DEV_ALLOWED
    protocol = io.readj(out/'protocol.json')
    cfg = protocol['source_config']
    center = np.array(cfg['x0'])
    cache = cache_read(out)
    freeze = io.readj(out/'selection_freeze.json')
    assert all(io.sha(out/p) == h for p,h in freeze['parameters'].items())
    verify_sources(out, protocol)
    specs = [('Baseline', 0, center, np.zeros(3), True), ('FixedGeometric', 0, center, np.ones(3), True)]
    for arm in ARMS:
        for seed in cfg['seeds']:
            r = io.readj(out/'runs'/f'{arm}_{seed}'/'selected.json')
            specs.append((arm, seed, np.array(r['theta']), np.array(r['rho']), seed == freeze['selected_seeds'][arm]))
    controls = [io.readj(CONTROL/'runs'/f'OriginalPCMA_{s}'/'selected.json') for s in cfg['seeds']]
    control_seed = min(controls, key=lambda r: (r['objective'], r['seed']))['seed']
    specs += [('OriginalPCMA', r['seed'], np.array(r['theta']), np.zeros(3), r['seed'] == control_seed) for r in controls]
    metrics, pairs, folds, entry = [], [], [], []
    for group, seed, theta, rho, selected in specs:
        p, local = predict(cache, theta, rho)
        met, pred, _ = sample_metrics(p, cache['truth'], cache['rows'], local)
        metrics.append(dict(scope='TrainingOOF', group=group, seed=seed, selected=selected, **met))
        io.jsonl(out/f'training_{group}_{seed}_predictions.jsonl', pred)
        if group == 'Baseline':
            baseline = pred
        else:
            pairs += io.pair_rows(baseline, pred, 'TrainingOOF', group+'_vs_baseline', seed)
        for f in range(3):
            ix = np.flatnonzero(cache['fold'] == f)
            metf, _, _ = sample_metrics(p[ix], cache['truth'][ix], [cache['rows'][i] for i in ix], local[ix])
            folds.append(dict(group=group, seed=seed, selected=selected, fold=f, **metf))
        if group == 'OriginalPCMA':
            old = next(r for r in controls if r['seed'] == seed)
            ev = evaluate(cache, theta, rho, cfg)
            assert (met['Top1_hits'], met['Top3_hits']) == (old['Top1_hits'], old['Top3_hits'])
            assert abs(ev['objective']-old['objective']) < 1e-12
    # Freeze verification precedes the only development feature read.
    DEV_ALLOWED = True
    dev = pd.read_csv(io.DATA/'validation_manifest.csv').merge(pd.read_csv(io.OLD/'features_validation.csv', float_precision='round_trip'), on='sample_id', validate='one_to_one')
    dev = dev[dev.fault_module_id.isin(io.MODULE_IDS)]
    assert len(dev) == 240 and dev.sample_id.is_unique
    cfg_up, cfg_sel = cfg['frozen_upstream'], cfg['frozen_selected']
    forest = pickle.loads((io.OLD/'models/rf.pkl').read_bytes())
    rows = [dict(sample_id=r['sample_id'], truth=r['fault_module_id'], module_name=r['module_name'], true_state=r['system_state']) for r in dev.to_dict('records')]
    obs = [observation(r) for r in dev.to_dict('records')]
    truth = np.array([io.MODULE_IDS.index(r['truth']) for r in rows])
    base_runtime = SA16Chapter4Runtime(forest, cfg_up, cfg_sel, center)
    baseline_full = [base_runtime.predict(o, True) for o in obs]
    weights = np.array([[r['trace']['effective_weights'].get(s, 0) for s in io.ROUTES] for r in baseline_full])
    logs, mask = log_memberships(obs, cfg_up['module_model'])
    dc = dict(logs=logs, mask=mask, weights=weights, truth=truth, rows=rows, fold=np.zeros(240, int), temperatures={0: cfg_sel['temperatures']})
    for group, seed, theta, rho, selected in specs:
        runtime = PowerPoolRuntime(forest, cfg_up, cfg_sel, theta, rho)
        full = [dict(**row, **runtime.predict(o, True)) for row,o in zip(rows, obs)]
        p, local = predict(dc, theta, rho)
        met, pred, _ = sample_metrics(p, truth, rows, local)
        for i, r in enumerate(full):
            error = max(abs(r['scores'][m]-p[i,j]) for j,m in enumerate(io.MODULE_IDS))
            assert error < 1e-12 and r['ranking'] == pred[i]['ranking']
            assert r['trace']['active_routes'] == baseline_full[i]['trace']['active_routes']
            assert r['trace']['effective_weights'] == baseline_full[i]['trace']['effective_weights']
            entry.append(dict(scope='Development', group=group, seed=seed, sample_id=r['sample_id'], max_error=error, ranking_equal=True, upstream_unchanged=True))
        if group == 'Baseline':
            assert (met['Top1_hits'], met['Top3_hits']) == (155, 200)
            basepred = pred
            for r, b in zip(full, baseline_full):
                assert r['ranking'] == b['ranking'] and r['status'] == b['status']
        else:
            pairs += io.pair_rows(basepred, pred, 'Development', group+'_vs_baseline', seed)
        metrics.append(dict(scope='Development', group=group, seed=seed, selected=selected, **met))
        io.jsonl(out/f'development_{group}_{seed}_full.jsonl', full)
        io.jsonl(out/f'development_{group}_{seed}_predictions.jsonl', pred)
    io.csv(out/'performance.csv', metrics)
    io.csv(out/'fold_metrics.csv', folds)
    io.csv(out/'full_entry_checks.csv', entry)
    group_pairs(out, pairs)
    main = next(r for r in metrics if r['scope'] == 'Development' and r['group'] == 'PoolOnly' and r['selected'])
    io.dump(out/'completed.json', dict(primary_group='PoolOnly', primary_result=main, new_searches=6, new_candidates=5760,
        challenge_pass=main['Top1_hits']>=155 and main['Top3_hits']>=217,
        basic_gain=main['Top1_hits']>=155 and main['Top3_hits']>200,
        development_evaluations=1, additional_search=False, test_read=False, baseline_replaced=False))
    assert all(io.sha(out/p) == h for p,h in freeze['parameters'].items())
    verify_sources(out, protocol)
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'train', 'finish'])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    sys.addaudithook(guard)
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'train':
        train(args.out)
    else:
        finish(args.out)
