"""Opt-in local-probability calibration and explicit secondary-lift policy."""
from copy import deepcopy
import numpy as np

from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES, route_and_rank

TEMPERATURE_GRID = (.25, .5, 1., 2., 4.)
POLICIES = (
    {'name': 'OriginalSoft', 'calibrated': False, 'secondary_lift': True},
    {'name': 'NoLift', 'calibrated': False, 'secondary_lift': False},
    {'name': 'CalibratedLift', 'calibrated': True, 'secondary_lift': True},
    {'name': 'CalibratedNoLift', 'calibrated': True, 'secondary_lift': False},
)


def temperature_distribution(probabilities, state, temperature):
    """Conditional power calibration: q_i = p_i^(1/T) / sum_j p_j^(1/T)."""
    ids = ROUTES[state]
    if set(probabilities) != set(ids):
        raise ValueError('Local ID mismatch')
    a = np.array([probabilities[m] for m in ids], dtype=float)
    if not np.isfinite(a).all() or (a < 0).any() or not np.isclose(a.sum(), 1., atol=1e-7):
        raise ValueError('Local distribution invalid')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be positive and finite')
    if temperature == 1.:
        return dict(probabilities)
    positive = a > 0
    z = np.full_like(a, -np.inf)
    z[positive] = np.log(a[positive]) / temperature
    out = np.exp(z - z.max()); out /= out.sum()
    return dict(zip(ids, out.tolist()))


def rank_routes(system_probabilities, local_probabilities, temperatures=None,
                secondary_lift=True, mode='soft'):
    """Keep activation and route weights unchanged; export both score stages.

    No training or runtime true-route input is accepted. Temperature is an
    explicitly frozen per-route scalar, never a candidate-count multiplier.
    """
    if set(local_probabilities) != set(ROUTES):
        raise ValueError('All three local branches are required')
    temperatures = dict.fromkeys(ROUTES, 1.) if temperatures is None else temperatures
    if set(temperatures) != set(ROUTES):
        raise ValueError('Temperature routes mismatch')
    calibrated = {s: temperature_distribution(local_probabilities[s], s, temperatures[s]) for s in ROUTES}
    result = route_and_rank(system_probabilities, calibrated, mode)
    original_adjustment = result['adjusted_module']
    if mode == 'soft' and not secondary_lift and result['status'] == 'OK':
        result['after_adjustment'] = result['before_adjustment'].copy()
        result['ranking'] = sorted(result['candidate_ids'], key=lambda m: (-result['after_adjustment'][m], MODULE_IDS.index(m)))
        total = sum(result['after_adjustment'].values())
        result['metric_only_normalized'] = {m: v / total for m, v in result['after_adjustment'].items()}
        result['adjusted_module'] = None
    result['local_probability_original'] = deepcopy(local_probabilities)
    result['local_probability_calibrated'] = calibrated
    result['temperatures'] = dict(temperatures)
    result['secondary_lift_enabled'] = bool(secondary_lift)
    result['counterfactual_lift_module'] = original_adjustment if not secondary_lift else None
    return result


def calibrate_temperatures(oof_records):
    """Select T only from TRAIN out-of-fold local distributions and truths.

    NLL is averaged per module then across modules, not by route population.
    Ties prefer T closest to one on the log scale, then grid order.
    """
    temperatures = {}; candidates = []
    for state, ids in ROUTES.items():
        rows = [r for r in oof_records if r['state'] == state]
        if {r['truth'] for r in rows} != set(ids) or any(r['split'] != 'train' for r in rows):
            raise ValueError('Calibration requires TRAIN support for every module')
        results = []
        for index, t in enumerate(TEMPERATURE_GRID):
            by_module = {m: [] for m in ids}
            for r in rows:
                q = temperature_distribution(r['probabilities'], state, t)
                by_module[r['truth']].append(-float(np.log(max(q[r['truth']], 1e-15))))
            loss = float(np.mean([np.mean(v) for v in by_module.values()]))
            row = {'state': state, 'temperature': t, 'balanced_NLL': loss, 'n': len(rows), 'index': index}
            results.append(row); candidates.append(row)
        winner = min(results, key=lambda r: (r['balanced_NLL'], abs(np.log(r['temperature'])), r['index']))
        temperatures[state] = winner['temperature']
    return temperatures, candidates
