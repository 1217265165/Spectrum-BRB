"""Training-only caching of fixed rule matches; no different baseline learner.

Finite-difference optimizers repeatedly use identical antecedents. Obtain the
normalized weights by running the original inference on identity consequents.
Then vary consequents only. Ordinary prediction/timing uses original methods.
"""
import numpy as np
from spectrum_brb.comparisons.brb_p import BRBPAdapter
from spectrum_brb.comparisons.a_ibrb import AIBRBAdapter


class CachedBRBP(BRBPAdapter):
    def fit(self, *args, **kwargs):
        self._training_matches = {}
        self.cache_check_error = 0.
        try:
            return super().fit(*args, **kwargs)
        finally:
            self._training_matches = None

    def _brb_inference_with_beta(self, X, beta):
        cache = getattr(self, '_training_matches', None)
        if cache is None:
            return super()._brb_inference_with_beta(X, beta)
        key = (X.shape, X.tobytes())
        if key not in cache:
            cache[key] = super()._brb_inference_with_beta(X, np.eye(len(beta)))
            native = super()._brb_inference_with_beta(X, beta)
            fast = cache[key] @ beta; fast /= fast.sum(axis=1, keepdims=True)
            error = float(np.max(np.abs(native-fast)))
            self.cache_check_error = max(self.cache_check_error, error)
            if error > 1e-12: raise ArithmeticError('BRB-P training cache mismatch')
        result = cache[key] @ beta
        return result / result.sum(axis=1, keepdims=True)


class CachedAIBRB(AIBRBAdapter):
    def fit(self, *args, **kwargs):
        self._training_matches = {}
        self.cache_check_error = 0.
        try:
            return super().fit(*args, **kwargs)
        finally:
            self._training_matches = None

    def _interval_inference(self, X, n_classes, beliefs=None):
        cache = getattr(self, '_training_matches', None)
        if cache is None:
            return super()._interval_inference(X, n_classes, beliefs)
        beta = self.rule_beliefs if beliefs is None else beliefs
        key = (X.shape, X.tobytes())
        if key not in cache:
            cache[key] = super()._interval_inference(X, len(beta), np.eye(len(beta)))
            native = super()._interval_inference(X, n_classes, beta)
            fast = cache[key] @ beta; fast /= fast.sum(axis=1, keepdims=True)
            error = float(np.max(np.abs(native-fast)))
            self.cache_check_error = max(self.cache_check_error, error)
            if error > 1e-12: raise ArithmeticError('A-IBRB training cache mismatch')
        result = cache[key] @ beta
        return result / result.sum(axis=1, keepdims=True)
