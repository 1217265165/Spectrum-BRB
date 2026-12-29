"""Full observation-to-output interface using the frozen Chapter 4 kernel."""
from copy import deepcopy
from spectrum_brb.optimization.parameters import validate, scalar_predict
from spectrum_brb.inference.system import FastFrozenRF, KnowledgeRuntime, observation, fuse
from spectrum_brb.inference.reference import compatibility_score
from spectrum_brb.inference.taxonomy import SYSTEM_CLASSES


class SA16Chapter4Runtime:
    def __init__(self, forest, upstream, selected, theta=None):
        self.upstream = deepcopy(upstream)
        self.selected = deepcopy(selected)
        if selected['selected_policy']['secondary_lift'] or not selected['selected_policy']['calibrated']:
            raise ValueError('Chapter 4 requires the frozen calibrated no-lift policy')
        self.theta = validate(upstream['theta'] if theta is None else theta).copy()
        self.rf = FastFrozenRF(forest)
        self.knowledge = KnowledgeRuntime(upstream['knowledge'])

    def predict(self, observed_features, trace=False):
        f = observation(observed_features)
        p, weight = fuse(self.rf.predict(f), self.knowledge.infer(f), self.upstream['fusion'])
        system = dict(zip(SYSTEM_CLASSES, p))
        evidence = compatibility_score(f, self.upstream['module_model'])
        local, result = scalar_predict(system, evidence, self.theta, self.selected['temperatures'])
        output = dict(system_probabilities=system, ranking=result['ranking'],
                      scores=result['after_adjustment'], status=result['status'])
        if trace:
            output['trace'] = dict(rf_weight=weight, local=local, **result)
        return output
