"""Training reference intervals and module compatibility used by the frozen model.

Training labels estimate fuzzy reference intervals. These are supervised
researcher settings, not expert-calibrated rules or physical device limits.
Inference consumes existing observed features only; no latent generation data.
"""
import numpy as np
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES

FEATURES_BY_ROUTE = {
    'amp_error': ('offset_db', 'shape_rmse', 'ripple_hp', 'offset_slope', 'X35', 'tail_asym', 'X36'),
    'freq_error': ('shape_rmse', 'freq_shift_score', 'ripple_hp', 'X35', 'X36',
                   'band_offset_db_1', 'band_offset_db_2', 'band_offset_db_3', 'band_offset_db_4'),
    'ref_error': ('offset_db', 'shape_rmse', 'offset_slope', 'tail_asym'),
}
MECHANISM_GROUPS = (('SA16_01', 'SA16_08'), ('SA16_07', 'SA16_13', 'SA16_14', 'SA16_15'),
                    ('SA16_03', 'SA16_11'))
AMBIGUITY = (('SA16_01', 'SA16_08'),)


def fit_reference_intervals(frame, shared_mechanisms=False):
    """TRAIN only: 10/90 percentiles, max(interval width, 0.1 route P90-P10).

Only ID/state labels are used for grouping. No severity/seed/parameter fields.
Default retains 16 supervised profiles except the pooled 01/08 ambiguity group.
The shared alternative also pools equal-loss and similar-compression mechanisms.
"""
    if set(frame['split']) != {'train'}:
        raise ValueError('Reference fitting accepts only explicit training rows')
    normal = frame[frame.system_state == 'normal']
    abnormal = frame[frame.fault_module_id.isin(MODULE_IDS)]
    if normal.empty or set(abnormal.fault_module_id) != set(MODULE_IDS):
        raise ValueError('All modules and normal training support required')
    groups = MECHANISM_GROUPS if shared_mechanisms else AMBIGUITY
    profiles = {}
    for state, ids in ROUTES.items():
        features = FEATURES_BY_ROUTE[state]
        population = abnormal[abnormal.fault_module_id.isin(ids)]
        for mid in ids:
            group = next((g for g in groups if mid in g), (mid,))
            rows = abnormal[abnormal.fault_module_id.isin(group)]
            refs = {}
            for f in features:
                arrays = [part[f].to_numpy(dtype=float) for part in (population, rows, normal)]
                if any(not np.isfinite(a).all() for a in arrays):
                    raise ValueError('Nonfinite training feature: '+f)
                lo, hi = np.quantile(arrays[1], [.1, .9])
                span = np.diff(np.quantile(arrays[0], [.1, .9]))[0]
                noise = np.diff(np.quantile(arrays[2], [.1, .9]))[0]
                width = max(float(hi-lo), .1*float(span), float(noise), 1e-12)
                refs[f] = dict(low=float(lo), high=float(hi), width=width)
            profiles[mid] = dict(state=state, pooled_ids=list(group), training_n=len(rows), references=refs)
    return dict(protocol='sa16_response_compatibility_dev_v1', shared_mechanisms=shared_mechanisms,
                quantiles=[.1, .9], population_floor_fraction=.1, profiles=profiles)


def compatibility_score(features, model):
    """score=1+3*mean(exp(-d^2/2)); d=distance outside interval / width.

Range stays [1,4], as in the previous scoring branch. No new classifier or
posterior normalization is inserted; prior, exponent, floor and routing follow
the original downstream functions unchanged.
"""
    result = {}
    for mid in MODULE_IDS:
        memberships = []
        for f, ref in model['profiles'][mid]['references'].items():
            value = float(features[f])
            if not np.isfinite(value):
                raise ValueError('Nonfinite observed feature: '+f)
            d = max(ref['low']-value, value-ref['high'], 0.)/ref['width']
            memberships.append(float(np.exp(-.5*min(d, 40.)**2)))
        result[mid] = 1.+3.*float(np.mean(memberships))
    return result
