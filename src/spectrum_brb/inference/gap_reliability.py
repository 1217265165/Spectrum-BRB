"""Training-reference deletion stability for the frozen support-gap scorer."""
from copy import deepcopy
import numpy as np
from spectrum_brb.inference.support_gaps import fit_gaps, select_gaps, gap_penalties, corrected_logs
from spectrum_brb.inference.pooling import aggregate, GROUPS
from spectrum_brb.inference.runtime import SA16Chapter4Runtime
from spectrum_brb.inference.system import observation, fuse
from spectrum_brb.inference.taxonomy import MODULE_IDS, SYSTEM_CLASSES
from spectrum_brb.optimization.parameters import scalar_predict


def fit_reliability(frame, model, gaps):
    # Re-estimation is solely a population/provenance check, not a new gap fit.
    reproduced = fit_gaps(frame, model)
    if reproduced != gaps:
        raise ValueError('Frozen gap model does not match the reference-training population')
    result = deepcopy(gaps)
    for mid in MODULE_IDS:
        profile = model['profiles'][mid]
        rows = frame[frame.fault_module_id.isin(profile['pooled_ids'])]
        for feature, ref in profile['references'].items():
            entry = result['profiles'][mid][feature]
            values = rows[feature].to_numpy(float)
            replicas = [select_gaps(np.delete(values, i), ref['low'], ref['high'], entry['scale'])
                        for i in range(len(values))] if entry['gaps'] else []
            entry['persistence'] = [float(np.mean([any(a < (lo+hi)/2 < b for a, b in replica)
                                                 for replica in replicas])) for lo, hi in entry['gaps']]
    assert result['profiles']['SA16_01'] == result['profiles']['SA16_08']
    result['reliability_definition'] = 'Leave-one-reference-out midpoint persistence; frozen endpoints and scale'
    return result


def reliability_arrays(observations, model, reliability):
    logs, mask, penalty = gap_penalties(observations, model, reliability)
    unstable = np.zeros_like(penalty)
    for j, mid in enumerate(MODULE_IDS):
        for k, feature in enumerate(model['profiles'][mid]['references']):
            ref = reliability['profiles'][mid][feature]
            c = np.asarray(ref['persistence'], float)
            if c.shape != (len(ref['gaps']),) or not np.isfinite(c).all() or np.any((c < 0) | (c > 1)):
                raise ValueError('Invalid gap persistence')
            x = np.asarray([float(row[feature]) for row in observations])
            for (a, b), stability in zip(ref['gaps'], c):
                d = np.maximum(0., np.minimum(x-a, b-x))/ref['scale']
                unstable[:, j, k] += (1-stability)*.5*np.minimum(d, 40.)**2
    if np.any(unstable > penalty+1e-12):
        raise ValueError('Unstable penalty cannot exceed the original penalty')
    return logs, mask, penalty, unstable


def reliability_logs(logs, penalty, unstable, eta, kappa):
    kappa = np.asarray(kappa, float)
    if kappa.shape != (3,) or not np.isfinite(kappa).all() or np.any((kappa < 0) | (kappa > 1)):
        raise ValueError('Three finite reliability coordinates in [0,1] are required')
    if unstable.shape != penalty.shape or not np.isfinite(unstable).all() or np.any(unstable < 0) or np.any(unstable > penalty):
        raise ValueError('Invalid unstable-penalty array')
    adjusted = penalty.copy()
    for g, ids in enumerate(GROUPS):
        adjusted[:, ids] -= kappa[g]*unstable[:, ids]
    return corrected_logs(logs, adjusted, eta)


class ReliabilityPoolRuntime(SA16Chapter4Runtime):
    def __init__(self, forest, upstream, selected, theta, rho, eta, reliability, kappa):
        super().__init__(forest, upstream, selected, theta)
        self.rho, self.eta = np.asarray(rho), np.asarray(eta)
        self.reliability, self.kappa = deepcopy(reliability), np.asarray(kappa)

    def predict(self, observed_features, trace=False):
        f = observation(observed_features)
        p, weight = fuse(self.rf.predict(f), self.knowledge.infer(f), self.upstream['fusion'])
        system = dict(zip(SYSTEM_CLASSES, p))
        logs, mask, penalty, unstable = reliability_arrays([f], self.upstream['module_model'], self.reliability)
        adjusted = reliability_logs(logs, penalty, unstable, self.eta, self.kappa)
        evidence = dict(zip(MODULE_IDS, aggregate(adjusted, mask, self.rho)[0]))
        local, result = scalar_predict(system, evidence, self.theta, self.selected['temperatures'])
        output = dict(system_probabilities=system, ranking=result['ranking'],
                      scores=result['after_adjustment'], status=result['status'])
        if trace:
            output['trace'] = dict(rf_weight=weight, local=local, evidence=evidence,
                                  rho=self.rho.tolist(), eta=self.eta.tolist(), kappa=self.kappa.tolist(), **result)
        return output
