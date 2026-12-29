"""Researcher-set SA16 evidence rules using only the existing feature pool.

No module labels, severity, latent kernels, parameters or seeds enter scoring.
Directional rules are fixed before fitting any scales. Weakly identifiable
modules deliberately share evidence; this is not an expert-calibrated rule base.
"""
import numpy as np
from spectrum_brb.inference.taxonomy import MODULE_IDS, Calibration, ROUTES, local_distribution

# Tuple entries: existing feature name, direction (+/-/absolute deviation).
LOSS = (("offset_db", "negative"),)
COMPRESSION = LOSS + (("shape_rmse", "positive"),)
SHIFT = (("freq_shift_score", "positive"),)
RULES = {
    "SA16_01": LOSS,
    "SA16_02": (("offset_slope", "negative"),),
    "SA16_03": COMPRESSION,
    "SA16_04": SHIFT,
    "SA16_05": SHIFT,
    "SA16_06": SHIFT,
    "SA16_07": LOSS,
    "SA16_08": LOSS,
    "SA16_09": (("tail_asym", "positive"), ("shape_rmse", "positive")),
    "SA16_10": (("offset_slope", "positive"),),
    "SA16_11": COMPRESSION,
    "SA16_12": (("ripple_hp", "absolute"), ("shape_rmse", "positive")),
    "SA16_13": LOSS,
    "SA16_14": LOSS,
    "SA16_15": LOSS,
    "SA16_16": (("X35", "negative"),),
}
LIMITS = {
    "SA16_01": "Structurally equivalent to SA16_08 under equal controls; shared score and tied calibration.",
    "SA16_02": "Negative residual slope is a low-pass response proxy, not device-specific proof.",
    "SA16_03": "Loss/shape evidence shared with IF compression; no unique mixer identification claim.",
    "SA16_04": "Existing shift score cannot uniquely attribute frequency displacement.",
    "SA16_05": "No independent correlation-length observation; shares frequency-change evidence.",
    "SA16_06": "No independently measured LO frequency; shares shift evidence.",
    "SA16_07": "Global LO-conversion loss overlaps other constant-gain mechanisms.",
    "SA16_08": "Same evidence and calibration as SA16_01; Top-K coverage is not discrimination.",
    "SA16_09": "Positive tail/shape proxy for interpolation-node error; not physical memory proof.",
    "SA16_10": "Positive slope follows frozen compensation direction only.",
    "SA16_11": "Loss/shape evidence shared with first-mixer compression.",
    "SA16_12": "Deviation magnitude only; quantization is not strictly monotonic. Keep all ADC samples.",
    "SA16_13": "Frozen fixed-detuning response is constant loss, not ripple; uses shared loss evidence.",
    "SA16_14": "Digital gain bias is not distinguishable from all other gain losses by this evidence.",
    "SA16_15": "Fixed-CW detector bias has no unique texture; shared loss evidence.",
    "SA16_16": "Reduced first-difference variance is only a smoothing proxy.",
}
FEATURES = tuple(sorted({f for rule in RULES.values() for f, _ in rule}))


def fit_scales(train_features, normal_mask):
    """Center: normal TRAIN median. Scale: all TRAIN absolute-deviation P95.

    Only normal-vs-abnormal training labels determine the reference pool.
    Module labels are not consumed. Constant features contribute neutral evidence.
    """
    if len(train_features) != len(normal_mask) or not np.any(normal_mask):
        raise ValueError("Training normal reference is required")
    values = np.array([[row[f] for f in FEATURES] for row in train_features])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite training features")
    centers = np.median(values[np.asarray(normal_mask, bool)], axis=0)
    scale = np.quantile(np.abs(values-centers), .95, axis=0)
    return {f: {"center": float(c), "scale": float(s), "constant": bool(s <= 1e-12),
                "source": "training_only: normal median / all-training abs-deviation P95"}
            for f, c, s in zip(FEATURES, centers, scale)}


def score(features, scales):
    # Reject missing input instead of borrowing defaults from the legacy engine.
    values = {f: float(features[f]) for f in FEATURES}
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite local features")
    result = {}
    for mid in MODULE_IDS:
        evidence = []
        for f, direction in RULES[mid]:
            stat = scales[f]
            z = 0. if stat["constant"] else (values[f]-stat["center"])/stat["scale"]
            if direction == "negative": z = -z
            elif direction == "absolute": z = abs(z)
            evidence.append(float(np.clip(z, 0., 1.)))
        result[mid] = 1. + 3. * float(np.mean(evidence))
    return result


def project_parameters(values):
    """Box projection plus predeclared ambiguity equality, not expert penalty.

    19 stored slots, 18 effective dimensions: prior_scale_01 == prior_scale_08.
    The equality prevents optimized prior asymmetry from masquerading as evidence.
    """
    x = np.asarray(values, float)
    if x.shape != (19,) or not np.isfinite(x).all():
        raise ValueError("Expected 19 finite parameters")
    x = np.clip(x, .1, 5.)
    x[0] = x[7] = (x[0]+x[7]) / 2
    return x


def all_local(evidence, parameters):
    c = Calibration(tuple(parameters))
    if abs(c.values[0]-c.values[7]) > 1e-12:
        raise ValueError("AMB_REF_01 calibration must be equal")
    return {s: local_distribution(s, {m: evidence[m] for m in ids},
                                 dict.fromkeys(ids, 1./len(ids)), c)
            for s, ids in ROUTES.items()}
