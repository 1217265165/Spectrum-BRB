"""Optional generalized-mean aggregation of existing interval memberships.

No feature, interval, module support, upstream probability or ranking rule changes.
The arithmetic endpoint is the original scorer; the geometric endpoint penalizes
contradictory evidence more strongly. The pooling order is shared within a route.
"""
import numpy as np
from scipy.special import logsumexp
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES, SYSTEM_CLASSES
from spectrum_brb.inference.reference import compatibility_score
from spectrum_brb.optimization.parameters import scalar_predict
from spectrum_brb.inference.runtime import SA16Chapter4Runtime
from spectrum_brb.inference.system import observation, fuse

GROUPS = tuple(np.array([MODULE_IDS.index(m) for m in ids]) for ids in ROUTES.values())


def log_memberships(observations, model):
    """Padded N x 16 x F tensor plus a mask; padding never enters an average."""
    size = max(len(model['profiles'][m]['references']) for m in MODULE_IDS)
    values = np.zeros((len(observations), 16, size))
    mask = np.zeros((16, size), dtype=bool)
    for j, mid in enumerate(MODULE_IDS):
        for k, (feature, ref) in enumerate(model['profiles'][mid]['references'].items()):
            x = np.array([float(row[feature]) for row in observations])
            if not np.isfinite(x).all() or ref['width'] <= 0:
                raise ValueError('Invalid observed feature or frozen reference')
            d = np.maximum(np.maximum(ref['low']-x, x-ref['high']), 0.) / ref['width']
            values[:, j, k] = -.5 * np.minimum(d, 40.) ** 2
            mask[j, k] = True
    return values, mask


def aggregate(log_mu, mask, rho):
    """E=1+3*M_(1-rho)(mu), rho in [0,1], with an exact arithmetic branch."""
    a = np.asarray(log_mu, float)
    mask = np.asarray(mask, bool)
    rho = np.asarray(rho, float)
    if rho.shape != (3,) or not np.isfinite(rho).all() or np.any((rho < 0) | (rho > 1)):
        raise ValueError('Three pooling coordinates must be in [0,1]')
    if a.ndim != 3 or a.shape[1:] != mask.shape or a.shape[1] != 16:
        raise ValueError('Invalid membership dimensions')
    if not np.isfinite(a).all() or np.any(a > 0) or not mask.any(axis=1).all():
        raise ValueError('Invalid log membership or empty feature support')
    result = np.empty(a.shape[:2])
    for g, ids in enumerate(GROUPS):
        for j in ids:
            v = a[:, j, mask[j]]
            order = 1. - rho[g]
            if rho[g] == 0.:
                pooled = np.exp(v).mean(axis=1)
            elif order == 0.:
                pooled = np.exp(v.mean(axis=1))
            else:
                # Centering avoids cancellation near the geometric endpoint.
                center = v.mean(axis=1, keepdims=True)
                centered = (v-center)*order
                small = np.max(np.abs(centered), axis=1) < .1
                correction = np.empty(len(v))
                correction[small] = np.log1p(np.expm1(centered[small]).mean(axis=1))
                correction[~small] = logsumexp(centered[~small], axis=1)-np.log(v.shape[1])
                pooled = np.exp(center[:, 0] + correction/order)
            result[:, j] = 1. + 3.*pooled
    return result


class PowerPoolRuntime(SA16Chapter4Runtime):
    def __init__(self, forest, upstream, selected, theta, rho):
        super().__init__(forest, upstream, selected, theta)
        self.rho = np.asarray(rho, float).copy()
        if self.rho.shape != (3,) or np.any((self.rho < 0) | (self.rho > 1)) or not np.isfinite(self.rho).all():
            raise ValueError('Invalid pooling parameter')

    def predict(self, observed_features, trace=False):
        f = observation(observed_features)
        p, weight = fuse(self.rf.predict(f), self.knowledge.infer(f), self.upstream['fusion'])
        system = dict(zip(SYSTEM_CLASSES, p))
        logs, mask = log_memberships([f], self.upstream['module_model'])
        evidence = dict(zip(MODULE_IDS, aggregate(logs, mask, self.rho)[0]))
        local, result = scalar_predict(system, evidence, self.theta, self.selected['temperatures'])
        output = dict(system_probabilities=system, ranking=result['ranking'],
                      scores=result['after_adjustment'], status=result['status'])
        if trace:
            output['trace'] = dict(rf_weight=weight, local=local, evidence=evidence,
                original_evidence=compatibility_score(f, self.upstream['module_model']),
                pooling_rho=self.rho.tolist(), **result)
        return output
