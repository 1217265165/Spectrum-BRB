"""Three existing evidence exponents, conditional on a frozen support scorer."""
import numpy as np
from spectrum_brb.optimization.parameters import batch_predict, objective, validate


def decode(raw, center):
    gamma = np.asarray(raw, float)
    if gamma.shape != (3,) or not np.isfinite(gamma).all():
        raise ValueError('Expected three finite sensitivity coordinates')
    theta = validate(center).copy()
    theta[16:] = np.clip(gamma, .1, 5.)
    return theta


def predict(cache, theta):
    p = np.zeros_like(cache['evidence'])
    local = np.zeros_like(p)
    for fold, temperatures in cache['temperatures'].items():
        ix = np.flatnonzero(cache['fold'] == fold)
        p[ix], local[ix], _ = batch_predict(cache['evidence'][ix], cache['weights'][ix], theta, temperatures)
    return p, local


def evaluate(cache, raw, config, initial_hits, fixed_regularizer):
    theta = decode(raw, config['x0'])
    p, _ = predict(cache, theta)
    result = objective(p, cache['truth'], theta, config['x0'], **config['coefficients']['Full'])
    n = len(p)
    n1, n3 = round(result['Top1']*n), round(result['Top3']*n)
    deficit = (max(0, initial_hits[0]-n1)+max(0, initial_hits[1]-n3))/n
    result.update(original_objective=result['objective'], fixed_regularizer=fixed_regularizer,
                  objective=result['objective']+fixed_regularizer, Top1_hits=n1, Top3_hits=n3,
                  feasible=deficit == 0, normalized_deficit=deficit, theta=theta.tolist(),
                  raw_coordinates=np.asarray(raw).tolist(), projected_coordinates=theta[16:].tolist(),
                  projected=bool(np.any(np.asarray(raw) != theta[16:])))
    return result
