"""Experimental penalties for unsupported gaps inside frozen reference intervals.

Only the reference-training portion defines support. No observation label, ID,
severity or neighbour retrieval is used at prediction time. This is a new
research parameterization, not a correction to the archived model.
"""
import numpy as np
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES, SYSTEM_CLASSES
from spectrum_brb.inference.pooling import log_memberships, aggregate, GROUPS
from spectrum_brb.inference.runtime import SA16Chapter4Runtime
from spectrum_brb.inference.system import observation, fuse
from spectrum_brb.optimization.parameters import scalar_predict


def select_gaps(values, low, high, scale, threshold=3., max_gaps=2, min_cluster=5):
    v = np.sort(np.asarray(values, float))
    if not np.isfinite(v).all() or scale <= 0:
        raise ValueError('Invalid reference observations or noise scale')
    candidates = [i for i in range(len(v)-1)
                  if low <= v[i] < v[i+1] <= high and v[i+1]-v[i] > threshold*scale]
    selected = []
    for i in sorted(candidates, key=lambda i: (-(v[i+1]-v[i]), v[i], i)):
        cuts = sorted(selected+[i])
        sizes = np.diff([-1]+cuts+[len(v)-1])
        if np.min(sizes) >= min_cluster:
            selected.append(i)
        if len(selected) == max_gaps:
            break
    return [[float(v[i]), float(v[i+1])] for i in sorted(selected)]


def fit_gaps(frame, model):
    if set(frame['split']) != {'train'}:
        raise ValueError('Gap reference fitting is restricted to training data')
    normal = frame[frame.system_state == 'normal']
    profiles = {}
    for mid in MODULE_IDS:
        profile = model['profiles'][mid]
        rows = frame[frame.fault_module_id.isin(profile['pooled_ids'])]
        route = frame[frame.system_state == profile['state']]
        if len(rows) != profile['training_n']:
            raise ValueError('Reference training population differs from frozen model: '+mid)
        references = {}
        for feature, ref in profile['references'].items():
            values = rows[feature].to_numpy(float)
            lo, hi = np.quantile(values, [.1, .9])
            np.testing.assert_allclose([lo, hi], [ref['low'], ref['high']], atol=1e-12, rtol=1e-10)
            scale = max(float(np.diff(np.quantile(normal[feature], [.1, .9]))[0]),
                        .1*float(np.diff(np.quantile(route[feature], [.1, .9]))[0]), 1e-12)
            references[feature] = dict(scale=scale, gaps=select_gaps(values, lo, hi, scale),
                                       training_n=len(rows))
        profiles[mid] = references
    assert profiles['SA16_01'] == profiles['SA16_08']
    return dict(profiles=profiles, threshold=3., max_gaps=2, min_cluster=5,
                source='Corresponding reference-training rows only; no severity labels')


def gap_penalties(observations, model, gaps):
    logs, mask = log_memberships(observations, model)
    penalty = np.zeros_like(logs)
    for j, mid in enumerate(MODULE_IDS):
        for k, feature in enumerate(model['profiles'][mid]['references']):
            ref = gaps['profiles'][mid][feature]
            x = np.array([float(row[feature]) for row in observations])
            for a, b in ref['gaps']:
                d = np.maximum(0., np.minimum(x-a, b-x))/ref['scale']
                penalty[:, j, k] += .5*np.minimum(d, 40.)**2
    return logs, mask, penalty


def corrected_logs(logs, penalty, eta):
    eta = np.asarray(eta, float)
    if eta.shape != (3,) or not np.isfinite(eta).all() or np.any((eta < 0) | (eta > 1)):
        raise ValueError('Three finite gap strengths in [0,1] are required')
    if logs.shape != penalty.shape or not np.isfinite(penalty).all() or np.any(penalty < 0):
        raise ValueError('Invalid gap penalties')
    result = logs.copy()
    for g, ids in enumerate(GROUPS):
        result[:, ids] -= eta[g]*penalty[:, ids]
    return result


class GapPoolRuntime(SA16Chapter4Runtime):
    def __init__(self, forest, upstream, selected, theta, rho, eta, gaps):
        super().__init__(forest, upstream, selected, theta)
        self.rho, self.eta, self.gaps = np.asarray(rho), np.asarray(eta), gaps

    def predict(self, observed_features, trace=False):
        f = observation(observed_features)
        p, weight = fuse(self.rf.predict(f), self.knowledge.infer(f), self.upstream['fusion'])
        system = dict(zip(SYSTEM_CLASSES, p))
        logs, mask, penalties = gap_penalties([f], self.upstream['module_model'], self.gaps)
        evidence = dict(zip(MODULE_IDS, aggregate(corrected_logs(logs, penalties, self.eta), mask, self.rho)[0]))
        local, result = scalar_predict(system, evidence, self.theta, self.selected['temperatures'])
        output = dict(system_probabilities=system, ranking=result['ranking'],
                      scores=result['after_adjustment'], status=result['status'])
        if trace:
            output['trace'] = dict(rf_weight=weight, local=local, evidence=evidence,
                                   rho=self.rho.tolist(), eta=self.eta.tolist(), **result)
        return output
