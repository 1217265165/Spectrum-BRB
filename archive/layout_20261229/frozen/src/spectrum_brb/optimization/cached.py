"""Fold-specific cached scoring, identical to full inference."""
import numpy as np
from spectrum_brb.inference.pooling import aggregate
from spectrum_brb.optimization.parameters import batch_predict

def predict(cache, theta, rho):
    evidence = aggregate(cache['logs'], cache['mask'], rho)
    p = np.zeros((len(evidence), 16))
    local = np.zeros_like(p)
    for f in sorted(set(cache['fold'])):
        ix = np.flatnonzero(cache['fold'] == f)
        p[ix], local[ix], _ = batch_predict(evidence[ix], cache['weights'][ix], theta, cache['temperatures'][int(f)])
    return p, local
