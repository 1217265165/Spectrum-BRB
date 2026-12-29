"""SA16 contracts and original routing policy, without a replacement classifier.

Local evidence must be explicitly provided for all routed modules. This module
never invents a missing score or calls the legacy merged-label fallback.
"""
from dataclasses import dataclass
from typing import Mapping

import numpy as np


MODULE_IDS = tuple("SA16_%02d" % i for i in range(1, 17))
SYSTEM_CLASSES = ("normal", "amp_error", "freq_error", "ref_error")
ROUTES = {
    "amp_error": tuple(MODULE_IDS[i - 1] for i in (2, 3, 7, 11, 12, 13, 14, 15, 16)),
    "freq_error": tuple(MODULE_IDS[i - 1] for i in (4, 5, 6)),
    "ref_error": tuple(MODULE_IDS[i - 1] for i in (1, 8, 9, 10)),
}
PARAMETER_NAMES = tuple("prior_scale_" + m for m in MODULE_IDS) + (
    "gamma_amp", "gamma_freq", "gamma_ref")


@dataclass(frozen=True)
class Calibration:
    """19 module calibration values, not BRB rule/attribute weights."""
    values: tuple

    def __post_init__(self):
        x = np.asarray(self.values, dtype=float)
        if x.shape != (19,) or not np.isfinite(x).all():
            raise ValueError("Exactly 19 finite SA16 calibration parameters required")
        if (x < 0.1).any() or (x > 5.0).any():
            raise ValueError("SA16 calibration parameters must lie in [0.1, 5.0]")
        object.__setattr__(self, "values", tuple(float(v) for v in x))

    @classmethod
    def initial(cls):
        # Preserve the old optimizer's 1.0 prior scales / 1.5 sensitivity start.
        return cls(tuple([1.0] * 16 + [1.5] * 3))


def _exact_values(values, keys, label):
    if set(values) != set(keys):
        raise ValueError(label + " keys do not match the frozen contract")
    a = np.array([values[k] for k in keys], dtype=float)
    if not np.isfinite(a).all() or (a < 0).any() or a.sum() <= 0:
        raise ValueError(label + " must be finite, nonnegative and nonzero")
    return a


def local_distribution(state, evidence: Mapping, priors: Mapping, calibration):
    """Old prior*score**sensitivity, floor, normalize with explicit SA16 IDs.

    evidence contains positive local feature scores, not generation parameters.
    priors must have a separately recorded source. No defaults are substituted.
    """
    ids = ROUTES[state]
    scores = _exact_values(evidence, ids, "local evidence")
    prior = _exact_values(priors, ids, "module prior")
    scales = np.array([calibration.values[MODULE_IDS.index(m)] for m in ids])
    scaled_prior = prior * scales
    scaled_prior /= scaled_prior.sum()
    gamma = calibration.values[16 + list(ROUTES).index(state)]
    with np.errstate(over='raise', invalid='raise'):
        raw = scaled_prior * scores ** gamma
    floored = np.maximum(raw, 0.005)
    probability = floored / floored.sum()
    return {
        "evidence": dict(zip(ids, scores.tolist())),
        "scaled_prior": dict(zip(ids, scaled_prior.tolist())),
        "raw_local_score": dict(zip(ids, raw.tolist())),
        "floored_local_score": dict(zip(ids, floored.tolist())),
        "local_probability": dict(zip(ids, probability.tolist())),
    }


def route_and_rank(system_probs, local_probabilities, mode="soft"):
    """Retain original 0.01/0.02/0.25 policies and secondary top-3 lift.

    All scores are exported in the fixed 16-ID order. A no-hypothesis case is
    explicitly reported, never turned into the old arbitrary uniform top-five.
    Exact ties use stable SA16 order rather than Python set iteration order.
    This deterministic tie convention must be frozen before formal evaluation.
    """
    p = _exact_values(system_probs, SYSTEM_CLASSES, "system probabilities")
    if not np.isclose(p.sum(), 1.0, atol=1e-7):
        raise ValueError("System input must be normalized")
    if mode not in ("soft", "hard", "all", "equal"):
        raise ValueError("Unknown routing mode")
    ranked = sorted(ROUTES, key=lambda s: -system_probs[s])
    hypotheses = [s for s in ranked if system_probs[s] > 0.01]
    if mode == "all":
        active = list(ROUTES)
    elif mode == "hard":
        active = ranked[:1]
    elif not hypotheses:
        return {"status": "NO_ACTIVE_HYPOTHESIS", "active_routes": [],
                "ranking": [], "before_adjustment": dict.fromkeys(MODULE_IDS, 0.0),
                "after_adjustment": dict.fromkeys(MODULE_IDS, 0.0),
                "metric_only_normalized": None, "candidate_ids": [],
                "effective_weights": {}, "adjusted_module": None}
    else:
        active = hypotheses[:1]
        if len(hypotheses) > 1 and system_probs[hypotheses[1]] > 0.02:
            active.append(hypotheses[1])
    if mode in ("all", "equal"):
        weights = dict.fromkeys(active, 1.0 / len(active))
    elif len(active) == 1:
        weights = {active[0]: 1.0}
    else:
        second = max(system_probs[active[1]] /
                     sum(system_probs[s] for s in active), 0.25)
        weights = {active[0]: 1.0 - second, active[1]: second}
    before = dict.fromkeys(MODULE_IDS, 0.0)
    candidates = []
    for state in active:
        if state not in local_probabilities:
            raise ValueError("Missing local probability branch: " + state)
        a = _exact_values(local_probabilities[state], ROUTES[state], state)
        if not np.isclose(a.sum(), 1.0, atol=1e-7):
            raise ValueError("Local distribution is not normalized")
        for m in ROUTES[state]:
            before[m] += weights[state] * local_probabilities[state][m]
            candidates.append(m)
    after = before.copy()
    adjusted = None
    if mode == "soft" and len(active) == 2:
        first, second = active
        if sum(v > 0 for v in local_probabilities[first].values()) > 3:
            best_secondary = max(ROUTES[second], key=lambda m: local_probabilities[second][m])
            third = sorted((before[m] for m in candidates), reverse=True)[2]
            if after[best_secondary] < third:
                after[best_secondary] = third + 1e-9
                adjusted = best_secondary
    ranking = sorted(candidates, key=lambda m: (-after[m], MODULE_IDS.index(m)))
    total = sum(after.values())
    return {"status": "OK", "active_routes": active,
            "effective_weights": weights, "candidate_ids": sorted(candidates),
            "before_adjustment": before, "after_adjustment": after,
            "metric_only_normalized": {m: v / total for m, v in after.items()},
            "ranking": ranking, "adjusted_module": adjusted}


def decompose_error(truth, trace):
    if truth not in MODULE_IDS:
        raise ValueError("Module evaluation requires an abnormal SA16 truth")
    rank = trace["ranking"]
    included = truth in trace["candidate_ids"]
    return {"candidate_covered": included, "candidate_count": len(trace["candidate_ids"]),
            "no_output": not rank, "route_excluded": not included,
            "within_candidate_top1_error": included and (not rank or rank[0] != truth),
            "top1": bool(rank and rank[0] == truth), "top3": truth in rank[:3],
            "reciprocal_rank": 1.0 / (rank.index(truth) + 1) if truth in rank else 0.0}
