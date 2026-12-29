"""One matched warm-start comparison within the existing pooling model."""
import os
for _key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[_key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import shutil
import sys
import numpy as np
import pandas as pd
import cma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import run_sa16_pool_sensitivity as six
from tools import run_sa16_rule_pcma as io
from tools.run_sa16_route_preservation import measure
from tools.run_sa16_rule_blend import group_pairs
from tools.run_sa16_top3_objective import sample_metrics
from BRB.sa16_pool_sensitivity import initial_coordinates, comparison_key, decode

SOURCE = ROOT/'Output/sa16_pool_sensitivity_fulltrain_20261213_200009'
ARMS = ['WarmJoint', 'Alternating']


def graft(block, context, coordinates):
    z = np.asarray(context, float).copy()
    if block == 'joint':
        return np.asarray(coordinates, float).copy()
    if block not in ['pool', 'gamma']:
        raise ValueError('Unknown optimization block')
    z[slice(0, 3) if block == 'pool' else slice(3, 6)] = coordinates
    return z


def verify(out):
    protocol = io.readj(out/'protocol.json')
    assert io.sha(out/'protocol.json') == io.readj(out/'protocol_hash.json')['sha256']
    for path, digest in protocol['source_hashes'].items():
        assert io.sha(path) == digest, path
    return protocol


def prepare():
    out = ROOT/'Output'/('sa16_pool_alternating_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    old = io.readj(SOURCE/'protocol.json')
    cfg = old['source_config']
    cache = six.read_cache(SOURCE)
    base, _, _ = measure(cache, np.array(cfg['x0']), np.zeros(3), cfg)
    assert (base['Top1_hits'], base['Top3_hits']) == (278, 395)
    audit = []
    for seed in cfg['seeds']:
        r = io.readj(SOURCE/'runs'/str(seed)/'selected.json')
        for mode, theta, rho in [('rho_only', cfg['x0'], r['rho']),
                                 ('gamma_only', r['theta'], [0]*3),
                                 ('joint', r['theta'], r['rho'])]:
            m, _, _ = measure(cache, np.array(theta), np.array(rho), cfg, base)
            audit.append(dict(seed=seed, mode=mode, **m))
    io.jsonl(out/'training_coupling_audit.jsonl', audit)
    io.dump(out/'initial.json', base)
    paths = [Path(__file__), ROOT/'tests/test_sa16_pool_alternating.py',
             ROOT/'tools/run_sa16_pool_sensitivity.py', ROOT/'tools/run_sa16_power_pool.py',
             ROOT/'BRB/sa16_pool_sensitivity.py', ROOT/'BRB/sa16_power_pool.py',
             ROOT/'BRB/sa16_ch4.py', ROOT/'BRB/sa16_ch4_runtime.py',
             ROOT/'BRB/sa16_adapter.py', ROOT/'BRB/sa16_route_revision.py',
             ROOT/'BRB/sa16_response_score_dev.py', SOURCE/'protocol.json',
             SOURCE/'inner.npz', SOURCE/'inner_rows.jsonl', SOURCE/'inner_temperatures.json',
             SOURCE/'isolation_rechecked.json', io.DATA/'train_manifest.csv', io.OLD/'features_train.csv']
    for seed in cfg['seeds']:
        paths += [SOURCE/'controls'/str(seed)/'selected.json', SOURCE/'runs'/str(seed)/'selected.json']
    for f in range(3):
        paths += [io.FOLDS/f'fold{f}'/n for n in ['rf.pkl', 'upstream.json', 'selected.json', 'model_hashes.json']]
    protocol = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), source_config=cfg,
        primary='Alternating; WarmJoint is matched control, never switch primary using development.',
        method='Same rho[3]+gamma[3] model, frozen alpha. Warm start each seed from ITS archived training-selected PoolOnly parameters.',
        motivation='Training-only factorial replay: removing gamma from joint selections exposes amplitude losses; joint gamma partially compensates. Test sequential coordinate learning, not a new score or new protection condition.',
        formula=old['formula'], objective=old['objective'], bounds=old['bounds'],
        initial_reference=cfg['x0'], regularization_center='Original alpha=1,gamma=1.5,rho=0, NOT the warm-start point.',
        comparison=old['comparison'], selection='Same global dual feasibility relative to 278/395, minimum original extended J, earliest evaluation ties. Both base and warm start retained. Across seeds minimum J then numeric seed. No subgroup protection.',
        warm_start='Archived PoolOnly selection separately for each prescribed seed, determined by original training J, not its development result. Historical budget disclosed, not counted as newly sampled.',
        alternating='80 global generations, 12 candidates each. Odd generations gamma only; even pool only. Two persistent 3D CMA distributions, each updated 40 times. Other block fixed to current feasible incumbent; accept full candidate only by SAME global comparison. Population uses a single frozen context per generation.',
        joint='80 global generations, 12 six-dimensional candidates each, same warm start, marginals and comparison.',
        solver='Projection for inference; raw active coordinates plus ordinal ranks to tell. Rank is not objective. Each block uses a prescribed independent RNG stream derived from the run seed.',
        sampling=dict(sigma=.3, marginal_pool=.1, marginal_gamma=.3, CMA_diagonal=cfg['CMA_diagonal'],
                      rng='numpy SeedSequence(seed).spawn(2); stream0 pool/joint, stream1 gamma'),
        budget=dict(arms=ARMS, seeds=cfg['seeds'], generations=80, population=12,
                    new_per_run=960, total_new=5760, initial_reference_evaluations_per_run=2),
        data='Same frozen 480 anomalous joint training OOF. Fold-specific models/references/calibration reused; no fitting.',
        regression='Baseline and warm starts reproduce original 480 scores/rankings before search. Full entry replay after parameter freeze.',
        development='Freeze all six configurations and two selected seeds before one 240-anomaly evaluation. Keep all seeds. No selection by development, no extra search afterward.',
        causal_scope='WarmJoint vs Alternating isolates block update under matched warm starts/new budgets. Comparisons with yesterday include additional historical+new search cost, not equal-total-budget optimizer superiority.',
        caveat='Exploratory extension after multiple historical development evaluations; not independent generalization evidence.',
        stopping='Exactly six runs; no additional constraints/scales/boundaries/seed selection. Test sealed; Word and baseline untouched.',
        source_hashes={str(p):io.sha(p) for p in paths})
    io.dump(out/'protocol.json', protocol)
    io.dump(out/'protocol_hash.json', dict(sha256=io.sha(out/'protocol.json')))
    for p in [Path(__file__), ROOT/'tests/test_sa16_pool_alternating.py']:
        shutil.copy2(p, out/p.name)
    six.save_cache(out, 'inner', cache)
    shutil.copy2(SOURCE/'isolation_rechecked.json', out/'isolation.json')
    for r in io.readj(out/'isolation.json'):
        assert not set(r['fit_ids']) & set(r['holdout_ids'])
        assert set(r['calibration_ids']) <= set(r['fit_ids'])
    p, _ = six.predict(cache, np.array(cfg['x0']), np.zeros(3))
    oldpred = io.jl(SOURCE/'TrainingOOF_Baseline_0_predictions.jsonl')
    lookup = {r['sample_id']:r for r in oldpred}
    np.testing.assert_allclose(p, [lookup[r['sample_id']]['probabilities'] for r in cache['rows']], atol=1e-12, rtol=0)
    checks = []
    for seed in cfg['seeds']:
        warm = io.readj(SOURCE/'controls'/str(seed)/'selected.json')
        z = np.r_[warm['rho'], np.array(warm['theta'])[16:]]
        met = six.evaluate(cache, z, cfg, base)
        assert abs(met['objective']-warm['objective']) < 1e-12
        assert (met['Top1_hits'], met['Top3_hits']) == (warm['Top1_hits'], warm['Top3_hits'])
        checks.append(dict(seed=seed, warm_train_hits=[met['Top1_hits'], met['Top3_hits']], objective_difference=met['objective']-warm['objective']))
    io.dump(out/'regression.json', dict(baseline_rows=480, warm_starts=checks))
    print('PREPARED', out, flush=True)


def solver(mean, scales, seed, stream, cfg):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[stream])
    return cma.CMAEvolutionStrategy(mean, .3, dict(seed=seed, popsize=12,
        CMA_stds=scales, CMA_diagonal=cfg['CMA_diagonal'],
        randn=lambda *shape: rng.standard_normal(shape),
        verbose=-9, verb_disp=0, verb_log=0, maxiter=80))


def train(out):
    protocol = verify(out)
    cfg = protocol['source_config']
    cache = six.read_cache(out)
    base = io.readj(out/'initial.json')
    winners = {}
    for arm in ARMS:
        wins = []
        for seed in cfg['seeds']:
            folder = out/'runs'/f'{arm}_{seed}'
            folder.mkdir(parents=True)
            warm = io.readj(SOURCE/'controls'/str(seed)/'selected.json')
            start = np.r_[warm['rho'], np.array(warm['theta'])[16:]]
            solvers = {'joint':solver(start, [1/3]*3+[1]*3, seed, 0, cfg)} if arm == 'WarmJoint' else {
                'pool':solver(start[:3], [1/3]*3, seed, 0, cfg),
                'gamma':solver(start[3:], [1]*3, seed, 1, cfg)}
            for block, es in solvers.items():
                expected = [.1]*3+[.3]*3 if block == 'joint' else ([.1]*3 if block == 'pool' else [.3]*3)
                np.testing.assert_allclose(es.stds, expected, atol=1e-12, rtol=0)
            io.dump(folder/'initial_scale.json', {b:dict(mean=e.mean.tolist(), marginal_std=e.stds.tolist()) for b,e in solvers.items()})
            records, updates = [], []
            best = None

            def calc(z, generation, role, block='joint'):
                nonlocal best
                r = dict(arm=arm, seed=seed, evaluation=len(records), generation=generation,
                         role=role, block=block, raw_coordinates=np.asarray(z).tolist(),
                         **six.evaluate(cache, z, cfg, base))
                r['projected'] = bool(np.any(np.asarray(z) != r['projected_coordinates']))
                if best is None or comparison_key(r) < comparison_key(best):
                    best = dict(r)
                records.append(r)
                return r

            calc(initial_coordinates(cfg['x0']), 0, 'baseline_anchor')
            calc(start, 0, 'archived_training_warm_start')
            for gen in range(1, 81):
                block = 'joint' if arm == 'WarmJoint' else ('gamma' if gen % 2 else 'pool')
                es = solvers[block]
                context = np.array(best['projected_coordinates'])
                samples = es.ask()
                before, sigma = es.mean.copy(), es.sigma
                batch = [calc(graft(block, context, z), gen, 'new_candidate', block) for z in samples]
                order = sorted(range(12), key=lambda i:comparison_key(batch[i]))
                ranks = np.empty(12, int)
                ranks[order] = np.arange(12)
                for row, rank in zip(batch, ranks):
                    row['solver_rank'] = int(rank)
                es.tell(samples, ranks.tolist())
                updates.append(dict(generation=gen, block=block, context=context.tolist(),
                    raw_tell=[z.tolist() for z in samples], solver_ranks=ranks.tolist(),
                    mean_before=before.tolist(), mean_after=es.mean.tolist(), sigma_before=float(sigma), sigma_after=float(es.sigma),
                    covariance_after=np.asarray(es.sm.variances).tolist(),
                    feasible_count=sum(r['feasible'] for r in batch),
                    min_sampled_objective=min(r['objective'] for r in batch),
                    selected_objective=best['objective'], selected_evaluation=best['evaluation'],
                    selected_Top1=best['Top1_hits'], selected_Top3=best['Top3_hits'],
                    initial_objective=base['objective'], warm_objective=warm['objective']))
            assert len(records) == 962 and best['feasible']
            best.update(projection_rate=sum(r['projected'] for r in records[2:])/960,
                        initial_theta=cfg['x0'], warm_start=start.tolist(),
                        updated_over_warm=best['objective'] < warm['objective'])
            io.jsonl(folder/'candidates.jsonl', records)
            io.jsonl(folder/'search_updates.jsonl', updates)
            io.dump(folder/'selected.json', best)
            wins.append(best)
            print('SEARCH_DONE', arm, seed, best['evaluation'], best['Top1_hits'], best['Top3_hits'], flush=True)
        winners[arm] = min(wins, key=lambda r:(r['objective'], r['seed']))['seed']
    io.dump(out/'selection_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(),
        primary='Alternating', selected_seeds=winners, development_read=False,
        parameters={str(p.relative_to(out)):io.sha(p) for p in sorted((out/'runs').glob('*/selected.json'))}))
    verify(out)
    print('FROZEN', winners, flush=True)


def finish(out):
    cfg = verify(out)['source_config']
    freeze = io.readj(out/'selection_freeze.json')
    assert not (out/'completed.json').exists()
    for path, digest in freeze['parameters'].items():
        assert io.sha(out/path) == digest
    frame = six.load_train()
    cache = six.read_cache(out)
    metrics, pairs, folds = [], [], []
    specs = []
    for arm in ARMS:
        for seed in cfg['seeds']:
            r = io.readj(out/'runs'/f'{arm}_{seed}'/'selected.json')
            specs.append((arm, seed, np.array(r['theta']), np.array(r['rho']), freeze['selected_seeds'][arm] == seed))
    for scope in ['TrainingOOF', 'Development']:
        if scope == 'TrainingOOF':
            cc, ff, folders = cache, frame, {f:io.FOLDS/f'fold{f}' for f in range(3)}
            prefix = 'TrainingOOF'
        else:
            six.DEV_ALLOWED = True
            ff = pd.read_csv(io.DATA/'validation_manifest.csv').merge(pd.read_csv(io.OLD/'features_validation.csv', float_precision='round_trip'), on='sample_id', validate='one_to_one')
            ff = ff[ff.fault_module_id.isin(io.MODULE_IDS)].set_index('sample_id', drop=False)
            assert len(ff) == 240 and ff.index.is_unique
            folder = out/'development_model'
            folder.mkdir()
            io.dump(folder/'upstream.json', cfg['frozen_upstream'])
            io.dump(folder/'selected.json', cfg['frozen_selected'])
            shutil.copy2(io.OLD/'models/rf.pkl', folder/'rf.pkl')
            cc = six.build_cache(ff, pd.DataFrame(dict(sample_id=ff.index, fold=0)), {0:folder}, np.array(cfg['x0']), out, 'development')
            folders, prefix = {0:folder}, 'development'
        base = io.jl(SOURCE/f'{prefix}_Baseline_0_predictions.jsonl')
        bp, bl = six.predict(cc, np.array(cfg['x0']), np.zeros(3))
        bm, replaybase, _ = sample_metrics(bp, cc['truth'], cc['rows'], bl)
        assert [(r['sample_id'], r['ranking']) for r in base] == [(r['sample_id'], r['ranking']) for r in replaybase]
        metrics.append(dict(scope=scope, group='Baseline', seed=0, selected=True, **bm))
        io.jsonl(out/f'{prefix}_Baseline_0_predictions.jsonl', replaybase)
        for oldarm in ['PoolOnly', 'PoolSensitivity']:
            oldseed = io.readj(SOURCE/'all_selected_freeze.json')['selected_seeds'][oldarm]
            oldpred = io.jl(SOURCE/f'{prefix}_{oldarm}_{oldseed}_predictions.jsonl')
            oldp = np.array([r['probabilities'] for r in oldpred])
            oldr = io.readj(SOURCE/('controls' if oldarm == 'PoolOnly' else 'runs')/str(oldseed)/'selected.json')
            check, loc = six.predict(cc, np.array(oldr['theta']), np.array(oldr['rho']))
            np.testing.assert_allclose(check, oldp, atol=1e-12, rtol=0)
            mm, _, _ = sample_metrics(check, cc['truth'], cc['rows'], loc)
            metrics.append(dict(scope=scope, group=oldarm, seed=oldseed, selected=True, **mm))
            io.jsonl(out/f'{prefix}_{oldarm}_{oldseed}_predictions.jsonl', oldpred)
        predmap = {}
        for arm, seed, theta, rho, chosen in specs:
            mm, pred = six.replay(cc, ff, folders, theta, rho, out, f'{prefix}_{arm}_{seed}')
            metrics.append(dict(scope=scope, group=arm, seed=seed, selected=chosen, **mm))
            pairs += io.pair_rows(base, pred, scope, arm+'_vs_Baseline', seed)
            predmap[arm, seed] = pred
            p, local = six.predict(cc, theta, rho)
            if scope == 'TrainingOOF':
                for f in range(3):
                    ix = np.flatnonzero(cc['fold'] == f)
                    fm, _, _ = sample_metrics(p[ix], cc['truth'][ix], [cc['rows'][i] for i in ix], local[ix])
                    folds.append(dict(group=arm, seed=seed, selected=chosen, fold=f, **fm))
            print('REPLAY', scope, arm, seed, mm['Top1_hits'], mm['Top3_hits'], flush=True)
        chosenpred = predmap['Alternating', freeze['selected_seeds']['Alternating']]
        for oldarm in ['PoolOnly', 'PoolSensitivity']:
            oldseed = io.readj(SOURCE/'all_selected_freeze.json')['selected_seeds'][oldarm]
            pairs += io.pair_rows(io.jl(out/f'{prefix}_{oldarm}_{oldseed}_predictions.jsonl'), chosenpred, scope, 'Alternating_vs_'+oldarm, freeze['selected_seeds']['Alternating'])
        pairs += io.pair_rows(predmap['WarmJoint', freeze['selected_seeds']['WarmJoint']], chosenpred, scope, 'Alternating_vs_WarmJoint', freeze['selected_seeds']['Alternating'])
    io.csv(out/'performance.csv', metrics)
    io.csv(out/'fold_metrics.csv', folds)
    group_pairs(out, pairs)
    chosen = next(r for r in metrics if r['scope']=='Development' and r['group']=='Alternating' and r['selected'])
    io.dump(out/'completed.json', dict(primary=chosen, new_candidates=5760, new_runs=6,
        basic_gain=chosen['Top1_hits']>=155 and chosen['Top3_hits']>200,
        challenge_pass=chosen['Top1_hits']>=155 and chosen['Top3_hits']>=217,
        test_read=False, no_additional_search=True, development_evaluations=1))
    verify(out)
    print('COMPLETE', chosen, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare','train','finish'])
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    sys.addaudithook(six.guard)
    if args.stage == 'prepare': prepare()
    elif args.stage == 'train': train(args.out)
    else: finish(args.out)
