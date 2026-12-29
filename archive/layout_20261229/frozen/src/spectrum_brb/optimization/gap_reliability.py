"""Three reliability coordinates; frozen pooling, strengths and inference."""
import numpy as np
from spectrum_brb.inference.gap_reliability import reliability_logs
from spectrum_brb.inference.pooling import aggregate
from spectrum_brb.optimization.parameters import batch_predict, objective


def project(raw):
    raw = np.asarray(raw, float)
    if raw.shape != (3,) or not np.isfinite(raw).all():
        raise ValueError('Expected three finite reliability coordinates')
    return np.clip(raw, 0., 1.)


def predict(cache, kappa, source, theta):
    logs = reliability_logs(cache['logs'], cache['penalty'], cache['unstable'], source['eta'], kappa)
    evidence = aggregate(logs, cache['mask'], source['rho'])
    p, local = np.zeros_like(evidence), np.zeros_like(evidence)
    for fold, temperatures in cache['temperatures'].items():
        ix = np.flatnonzero(cache['fold'] == fold)
        p[ix], local[ix], _ = batch_predict(evidence[ix], cache['weights'][ix], theta, temperatures)
    return p, local


def evaluate(cache, raw, config, source):
    z = project(raw)
    p, _ = predict(cache, z, source, config['x0'])
    result = objective(p, cache['truth'], config['x0'], config['x0'], **config['coefficients']['Full'])
    n = len(p)
    n1, n3 = round(n*result['Top1']), round(n*result['Top3'])
    deficit = (max(0, source['Top1_hits']-n1)+max(0, source['Top3_hits']-n3))/n
    fixed = source['weighted_pool']+source['weighted_gap']
    regularizer = float(np.mean(z**2))
    result.update(original_objective=result['objective'], fixed_regularizer=fixed,
                  R_kappa=regularizer, weighted_kappa=.001*regularizer,
                  objective=result['objective']+fixed+.001*regularizer,
                  Top1_hits=n1, Top3_hits=n3, feasible=deficit == 0, normalized_deficit=deficit,
                  kappa=z.tolist(), raw_coordinates=np.asarray(raw).tolist(), projected_coordinates=z.tolist(),
                  projected=bool(np.any(np.asarray(raw) != z)), coordinate_displacement=float(np.linalg.norm(z)))
    return result
