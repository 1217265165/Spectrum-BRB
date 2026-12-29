"""Isolated SA16 input/scale repair; original softmax and fusion are retained."""
from copy import deepcopy
import math

import numpy as np

from spectrum_brb.inference.knowledge import aggregator
from spectrum_brb.inference.knowledge.layered_engine import LayeredBRBEngine
from spectrum_brb.inference.knowledge.normal_anchor import infer_normal_anchor, compute_anchor_score
from spectrum_brb.inference.knowledge.gating_prior import GatingPriorFusion, logit, softmax

STATES = ('normal', 'amp_error', 'freq_error', 'ref_error')
CN = ('正常', '幅度失准', '频率失准', '参考电平失准')
ALIAS = {'env_overrun_rate': 'X11', 'env_overrun_max': 'X12',
         'env_overrun_mean': 'X13'}


def observation(row):
    """Only numeric feature fields enter inference, never metadata or truth."""
    keys = ['X%d' % i for i in range(1, 40)] + [
        'offset_db', 'viol_rate_aligned', 'viol_energy_aligned', 'global_offset_db', 'shape_rmse', 'ripple_hp',
        'tail_asym', 'compress_ratio', 'compress_ratio_high', 'freq_shift_score',
        'offset_slope', 'high_low_energy_ratio'] + ['band_offset_db_%d' % i for i in range(1, 5)]
    result = {k: float(row[k]) for k in keys}
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError('Nonfinite observation; no fallback')
    for alias, key in [('bias', 'X1'), ('ripple_var', 'X2'), ('res_slope', 'X3'),
                       ('df', 'X4'), ('scale_consistency', 'X5')]:
        result[alias] = result[key]
    return result


def interface_features(features):
    f = dict(features)
    # Restore the measured residual offset, which alignment deliberately removed.
    f['global_offset_db'] = f['offset_db']
    for i in range(1, 5):
        f['band_offset_db_%d' % i] += f['offset_db']
    f['X1'] = f['offset_db']
    f['bias'] = f['X1']
    return f


def fit_configuration(rows, normal_mask, base_calibration, scale_adaptation):
    prepared = [interface_features(observation(r)) for r in rows]
    normal = [r for r, is_normal in zip(prepared, normal_mask) if is_normal]
    if not normal:
        raise ValueError('Missing normal training observations')
    c = deepcopy(base_calibration)
    c['normal_quantiles'] = {'median': {}, 'p95': {}}
    for key in prepared[0]:
        a = np.array([r[key] for r in normal])
        # Threshold comparisons use magnitudes, so signed P95 is inappropriate.
        c['normal_quantiles']['median'][key] = float(np.median(np.abs(a)))
        c['normal_quantiles']['p95'][key] = float(np.quantile(np.abs(a), .95))
    for alias, key in ALIAS.items():
        for stat in c['normal_quantiles']:
            c['normal_quantiles'][stat][alias] = c['normal_quantiles'][stat][key]
    # Old anchor consumes aligned low-band magnitude. Its global-level component
    # now uses the already available raw band residual mean, not a new feature.
    anchors = []
    for r in normal:
        a = dict(r)
        a['X14'] = a['band_offset_db_1']
        anchors.append(compute_anchor_score(a)['anchor_score'])
    c['T_low'] = max(.01, float(np.quantile(anchors, .95)))
    c['T_high'] = max(c['T_low'] + .2, float(np.quantile(anchors, .99)) + .1)
    scales = {}
    for i in range(1, 38):
        key = 'X%d' % i
        center = float(np.median([abs(r[key]) for r in normal]))
        span = float(np.quantile([abs(abs(r[key]) - center) for r in prepared], .95))
        scales[key] = {'center': center, 'span': span}
    return {'version': 'sa16_system_repair_v1', 'calibration': c,
            'scale_adaptation': bool(scale_adaptation), 'scales': scales,
            'fit_n': len(rows), 'normal_n': len(normal),
            'reference_source': 'TRAIN only; normal centers; pooled P95 deviations',
            'knowledge_temperature': 1.0}


class ScaledLayeredEngine(LayeredBRBEngine):
    def __init__(self, alpha, scales):
        super().__init__(alpha=alpha)
        self.scales = scales

    def _normalize_feature(self, feature_key, value):
        s = self.scales[feature_key]
        if s['span'] <= 1e-12:
            return 0.0
        return float(np.clip(abs(value - s['center']) / s['span'], 0, 1))


class KnowledgeRuntime:
    """Same branch/anchor/boost/reliability assembly with cached engine calls."""
    def __init__(self, config, repaired=True):
        self.config = deepcopy(config)
        self.repaired = repaired
        self.cal = self.config['calibration']
        alpha = self.cal.get('alpha_base', self.cal.get('alpha', 2.0))
        self.engine = (ScaledLayeredEngine(alpha, self.config['scales'])
                       if repaired and self.config.get('scale_adaptation') else LayeredBRBEngine(alpha))

    def infer(self, features, trace=False):
        f = interface_features(features) if self.repaired else features
        c = self.cal
        alpha = c.get('alpha_base', c.get('alpha', 2.0))
        anchor_input = dict(f)
        if self.repaired:
            anchor_input['X14'] = f['band_offset_db_1']
        anchor = infer_normal_anchor(anchor_input, c)
        reliability = aggregator.compute_reliability(f, c)
        # The legacy wrappers each calculate the same complete three-layer pass.
        # One pass is mathematically identical; no branch is removed.
        branch = self.engine.infer_full(f)
        act = [branch[s] for s in STATES[1:]]
        boosts = list(aggregator.compute_evidence_gating(f, c))
        normal = anchor['normal_logit'] * c.get('normal_prior_k', 1.0)
        logits = [normal] + [a + b for a, b in zip(act, boosts)]
        base = aggregator.softmax_with_temperature(logits, alpha)
        ranked = sorted(base, reverse=True)
        uncertain = (c.get('T_low', .10) < anchor['anchor_score'] < c.get('T_high', .35)
                     or max(base) < c.get('pmax_threshold', .55)
                     or ranked[0] - ranked[1] < c.get('margin_threshold', .15))
        effective = alpha
        if uncertain:
            effective = min(alpha * (1 + min(c.get('gamma', .5), .3) * (1 - reliability['reliability'])), alpha * 1.3)
            rel = [reliability[k] for k in ('rel_amp', 'rel_freq', 'rel_ref')]
            logits = [normal] + [a + b * r for a, b, r in zip(act, boosts, rel)]
        p = np.asarray(aggregator.softmax_with_temperature(logits, effective))
        temperature = self.config.get('knowledge_temperature', 1.0)
        if temperature != 1:
            z = np.log(np.clip(p, 1e-15, 1)) / temperature
            p = np.exp(z - z.max()); p /= p.sum()
        if trace:
            return p, {'branch': branch, 'anchor': anchor, 'boosts': boosts,
                       'logits': logits, 'alpha': effective, 'reliability_applied': uncertain}
        return p


class FastFrozenRF:
    """Single-sample serial forest sum, identical order and float32 tree input."""
    def __init__(self, forest):
        if list(forest.classes_) != [0, 1, 2, 3] or forest.n_outputs_ != 1:
            raise ValueError('Unexpected frozen RF class order')
        self.forest = forest

    def predict(self, features):
        x = np.asarray([[features['X%d' % i] for i in range(1, 38)]], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite RF input')
        p = np.zeros((1, 4), dtype=np.float64)
        for tree in self.forest.estimators_:
            p += tree.predict_proba(x, check_input=False)
        p /= len(self.forest.estimators_)
        return p[0]


def fuse(rf_p, kb_p, config):
    p = GatingPriorFusion(config).fuse(rf_p, kb_p)
    c = config['gated']
    # Match the fusion implementation including its 1e-10 input normalization.
    rf_norm = rf_p / (rf_p.sum() + 1e-10)
    calibrated = softmax(logit(rf_norm), c['temperature']) if c['temperature'] != 1 else rf_norm
    confidence = float(calibrated.max())
    w = c['w_min'] if confidence < c['threshold'] else float(np.clip(
        c['w_min'] + (confidence - c['threshold']) / (1 - c['threshold']) * (c['w_max'] - c['w_min']), c['w_min'], c['w_max']))
    return p, w
