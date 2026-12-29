"""Portable implementation of the archived pool and joint search protocols.

Projection affects the evaluated parameters; raw sampled coordinates and ordinal
candidate ranks are fed back to CMA-ES, matching the original runners.
"""
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import cma
from spectrum_brb.io import digest, write_json, write_jsonl
from spectrum_brb.optimization.cached import predict
from spectrum_brb.optimization.parameters import objective
from spectrum_brb.optimization.pool_parameters import decode, comparison_key


def evaluate(cache, coordinates, config, mode, baseline=None):
    raw = np.asarray(coordinates, float)
    center = np.asarray(config['x0'], float)
    if mode == 'pool':
        if raw.shape != (3,) or not np.isfinite(raw).all():
            raise ValueError('Pool mode requires three finite coordinates')
        theta, rho = center.copy(), np.clip(raw, 0., 1.)
        projected = rho
    elif mode == 'joint':
        theta, rho, projected = decode(raw, center)
    else:
        raise ValueError('Unknown parameterization')
    probabilities, _ = predict(cache, theta, rho)
    result = objective(probabilities, cache['truth'], theta, center,
                       **config['coefficients']['Full'])
    n = len(probabilities)
    n1, n3 = round(result['Top1']*n), round(result['Top3']*n)
    b1, b3 = (n1,n3) if baseline is None else baseline
    deficit = (max(0,b1-n1)+max(0,b3-n3))/n
    penalty = float(config['pool_penalty']*np.mean(rho**2))
    result.update(original_objective=result['objective'], R_pool=float(np.mean(rho**2)),
                  weighted_pool=penalty, objective=result['objective']+penalty,
                  Top1_hits=n1, Top3_hits=n3, feasible=deficit==0,
                  normalized_deficit=deficit, theta=theta.tolist(), rho=rho.tolist(),
                  projected_coordinates=projected.tolist(), projected=bool(np.any(raw!=projected)))
    return result


def search(cache, config, mode, output, input_hashes):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    center = np.asarray(config['x0'], float)
    initial = np.zeros(3) if mode=='pool' else np.r_[np.zeros(3),center[16:]]
    base = evaluate(cache, initial, config, mode)
    baseline = (base['Top1_hits'],base['Top3_hits'])
    if list(baseline) != config['baseline_hits']:
        raise ValueError('Cache baseline differs from the frozen protocol')
    stds = config['pool_stds'] if mode=='pool' else config['joint_stds']
    write_json(output/'protocol.json', dict(config=config, parameterization=mode,
        frozen_utc=datetime.now(timezone.utc).isoformat(), input_hashes=input_hashes,
        code_hashes={str(p.relative_to(Path(__file__).parents[1])):digest(p)
                     for p in Path(__file__).parents[1].rglob('*.py')},cma_version=cma.__version__,
        comparison='feasibility; normalized deficit; original J plus pool penalty; evaluation index',
        projection='evaluate clipped coordinates; tell raw samples and candidate ranks',
        initial_marginal_std=(config['sigma0']*np.asarray(stds)).tolist(),
        development_read=False, test_read=False))
    winners=[]
    for seed in config['seeds']:
        folder=output/'runs'/str(seed)
        folder.mkdir(parents=True)
        es=cma.CMAEvolutionStrategy(initial, config['sigma0'], dict(seed=seed,
            popsize=config['population'],CMA_stds=stds,CMA_diagonal=config['CMA_diagonal'],
            verbose=-9,verb_log=0,verb_disp=0,maxiter=config['generations']))
        np.testing.assert_allclose(es.stds,config['sigma0']*np.asarray(stds),atol=1e-12,rtol=0)
        records,updates=[],[]
        best=None
        def measure(raw,generation):
            nonlocal best
            row=dict(seed=seed,generation=generation,evaluation=len(records),
                     raw_coordinates=np.asarray(raw).tolist(),
                     **evaluate(cache,raw,config,mode,baseline))
            if best is None or comparison_key(row)<comparison_key(best):
                best=dict(row)
            row.update(selected_evaluation=best['evaluation'], selected_objective=best['objective'])
            records.append(row)
            return row
        measure(initial,0)
        for generation in range(1,config['generations']+1):
            samples=es.ask()
            batch=[measure(z,generation) for z in samples]
            order=sorted(range(len(batch)),key=lambda i:comparison_key(batch[i]))
            ranks=[0]*len(batch)
            for rank,i in enumerate(order):
                ranks[i]=rank
            for row,rank in zip(batch,ranks):
                row['solver_rank']=rank
            before=es.mean.copy()
            sigma=float(es.sigma)
            es.tell(samples,ranks)
            updates.append(dict(generation=generation,raw_tell=samples,solver_ranks=ranks,
                mean_before=before,mean_after=es.mean.copy(),sigma_before=sigma,sigma_after=float(es.sigma),
                feasible_count=sum(r['feasible'] for r in batch),
                min_sampled_objective=min(r['objective'] for r in batch),
                selected_evaluation=best['evaluation'],selected_objective=best['objective'],
                initial_objective=base['objective']))
        assert best['feasible'] and (best['evaluation']==0 or best['objective']<base['objective'])
        best['projection_rate']=sum(r['projected'] for r in records[1:])/len(records[1:])
        write_jsonl(folder/'candidates.jsonl',records)
        write_jsonl(folder/'search_updates.jsonl',updates)
        write_json(folder/'selected.json',best)
        winners.append(best)
        print('Completed',mode,seed,'selected',best['evaluation'],flush=True)
    winner=min(winners,key=lambda r:(r['objective'],r['seed']))
    write_json(output/'selection_freeze.json',dict(selected_seed=winner['seed'],
        selected_evaluation=winner['evaluation'],theta=winner['theta'],rho=winner['rho'],
        parameters={str(p.relative_to(output)):digest(p) for p in (output/'runs').glob('*/selected.json')},
        development_read=False,test_read=False))
    return winner
