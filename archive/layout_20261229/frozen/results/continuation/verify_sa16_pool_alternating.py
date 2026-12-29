"""Independent objective/ranking checks and replay of every CMA update."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import run_sa16_pool_alternating as run
from tools import run_sa16_pool_sensitivity as six
from tools import run_sa16_rule_pcma as io
from BRB.sa16_pool_sensitivity import comparison_key


def main(out):
    cfg = run.verify(out)['source_config']
    cache = six.read_cache(out)
    y = cache['truth']
    baseline = io.readj(out/'initial.json')
    maximum = 0.
    histories = 0
    winners = {}
    for arm in run.ARMS:
        selected = []
        for seed in cfg['seeds']:
            folder = out/'runs'/f'{arm}_{seed}'
            rows = io.jl(folder/'candidates.jsonl')
            updates = io.jl(folder/'search_updates.jsonl')
            best = io.readj(folder/'selected.json')
            assert len(rows) == 962 and len(updates) == 80
            for row in rows:
                z = np.array(row['raw_coordinates'])
                rho = np.clip(z[:3], 0, 1)
                theta = np.array(cfg['x0']); theta[16:] = np.clip(z[3:], .1, 5)
                np.testing.assert_array_equal(theta, row['theta'])
                np.testing.assert_array_equal(rho, row['rho'])
                p, _ = six.predict(cache, theta, rho)
                order = np.argsort(-p, axis=1, kind='stable')
                h1 = (order[:,0] == y) & (p[np.arange(len(y)), y] > 0)
                h3 = (order[:,:3] == y[:,None]).any(axis=1) & (p[np.arange(len(y)), y] > 0)
                assert (h1.sum(), h3.sum()) == (row['Top1_hits'], row['Top3_hits'])
                empirical = 1-np.mean([h1[y==m].mean() for m in range(16)])
                other = p.copy(); other[np.arange(len(y)), y] = -np.inf
                rank = np.maximum(0, .1+other.max(axis=1)-p[np.arange(len(y)),y]).mean()
                objective = empirical+.1*rank+.001*np.sum((theta[16:]-1.5)**2)+.001*np.mean(rho**2)
                maximum = max(maximum, abs(objective-row['objective']))
                assert abs(objective-row['objective']) < 1e-12
                assert row['feasible'] == (h1.sum() >= 278 and h3.sum() >= 395)
                assert abs(row['normalized_deficit']-(max(0,278-h1.sum())+max(0,395-h3.sum()))/480) < 1e-12
            start = np.array(rows[1]['projected_coordinates'])
            engines = {'joint':run.solver(start,[1/3]*3+[1]*3,seed,0,cfg)} if arm=='WarmJoint' else {
                'pool':run.solver(start[:3],[1/3]*3,seed,0,cfg),
                'gamma':run.solver(start[3:],[1]*3,seed,1,cfg)}
            for j, u in enumerate(updates):
                before = min(rows[:2+12*j], key=comparison_key)
                np.testing.assert_array_equal(u['context'], before['projected_coordinates'])
                batch = rows[2+12*j:2+12*(j+1)]
                expected = sorted(range(12),key=lambda i:comparison_key(batch[i]))
                ranks = np.empty(12,int); ranks[expected] = np.arange(12)
                np.testing.assert_array_equal(ranks, u['solver_ranks'])
                es = engines[u['block']]
                zs = es.ask()
                np.testing.assert_allclose(zs,u['raw_tell'],atol=1e-12,rtol=0)
                for z,r in zip(zs,batch):
                    np.testing.assert_array_equal(run.graft(u['block'],u['context'],z),r['raw_coordinates'])
                es.tell(zs,ranks.tolist())
                np.testing.assert_allclose(es.mean,u['mean_after'],atol=1e-12,rtol=0)
                np.testing.assert_allclose(es.sm.variances,u['covariance_after'],atol=1e-12,rtol=0)
                assert abs(es.sigma-u['sigma_after'])<1e-12
                best_so_far = min(rows[:2+12*(j+1)],key=comparison_key)
                assert u['selected_evaluation']==best_so_far['evaluation']
                histories += 1
            assert min(rows,key=comparison_key)['evaluation']==best['evaluation']
            assert best['projection_rate']==sum(r['projected'] for r in rows[2:])/960
            selected.append(best)
        winners[arm] = min(selected,key=lambda r:(r['objective'],r['seed']))['seed']
    assert winners==io.readj(out/'selection_freeze.json')['selected_seeds']
    output_rows = 0
    for path in out.glob('*_entry_checks.csv'):
        frame = pd.read_csv(path)
        assert frame.error.max()<1e-12 and frame.ranking_equal.all() and frame.weights_equal.all()
        output_rows += len(frame)
    for path in out.glob('*_predictions.jsonl'):
        rows = io.jl(path)
        assert len({r['sample_id'] for r in rows})==len(rows)
        for r in rows:
            p=np.array(r['probabilities']); ranking=[io.MODULE_IDS[j] for j in np.argsort(-p,kind='stable') if p[j]>0]
            assert ranking==r['ranking']
            assert bool(r['Top1'])==(ranking[:1]==[r['truth']])
            assert bool(r['Top3'])==(r['truth'] in ranking[:3])
    pairs = pd.read_csv(out/'paired_predictions.csv')
    for k in [1,3]:
        assert (pairs[f'recovered{k}'].astype(int)-pairs[f'new_error{k}'].astype(int)==pairs[f'new_Top{k}'].astype(int)-pairs[f'old_Top{k}'].astype(int)).all()
    run.verify(out)
    io.dump(out/'verification.json',dict(new_candidates=5760,anchors=12,cma_updates=histories,
        maximum_objective_difference=maximum,full_entry_rows=output_rows,paired_rows=len(pairs),
        selected_seeds=winners,source_hashes_unchanged=True,test_read=False))
    print('VERIFIED',histories,output_rows,maximum)


if __name__=='__main__': main(Path(sys.argv[1]))
