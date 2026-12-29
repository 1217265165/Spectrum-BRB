#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 confidence helper metrics for module posterior outputs.

The metrics in this module are report-only diagnostics. They do not alter
system classification, module posterior probabilities, or module Top-K order.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

_EPS = 1e-12


def _safe_normalize(probabilities: Sequence[float], eps: float = _EPS) -> List[float]:
    """Clip negative/non-finite values to zero and normalise to sum one."""
    vals: List[float] = []
    for p in probabilities:
        try:
            v = float(p)
        except (TypeError, ValueError):
            v = 0.0
        if not math.isfinite(v) or v < 0.0:
            v = 0.0
        vals.append(v)

    total = sum(vals)
    if total <= eps:
        return []
    return [v / total for v in vals]


def normalized_entropy(probabilities: List[float]) -> float:
    """Return natural-log normalised entropy in ``[0, 1]``.

    Candidate counts of one or zero return ``0.0`` by definition. A small
    epsilon is used inside the logarithm to avoid ``log(0)``.
    """
    k = len(probabilities)
    if k <= 1:
        return 0.0

    probs = _safe_normalize(probabilities)
    if not probs:
        return 0.0

    h = -sum(p * math.log(max(p, _EPS)) for p in probs)
    h_max = math.log(k)
    if h_max <= 0.0:
        return 0.0
    return float(min(max(h / h_max, 0.0), 1.0))


def probability_margin(probabilities: List[float]) -> float:
    """Return Top-1 probability minus Top-2 probability."""
    if len(probabilities) < 2:
        return 0.0
    probs = _safe_normalize(probabilities)
    if len(probs) < 2:
        return 0.0
    sorted_probs = sorted(probs, reverse=True)
    return float(sorted_probs[0] - sorted_probs[1])


def topk_concentration(probabilities: List[float], k: int = 3) -> float:
    """Return the sum of sorted Top-K probabilities.

    If fewer than ``k`` candidates are available, all candidates are summed.
    """
    if not probabilities:
        return 0.0
    probs = _safe_normalize(probabilities)
    if not probs:
        return 0.0
    sorted_probs = sorted(probs, reverse=True)
    kk = max(int(k), 1)
    return float(sum(sorted_probs[:kk]))


def confidence_level(
    entropy: Optional[float],
    margin: Optional[float],
    top3: Optional[float],
) -> str:
    """Return a rule-based confidence grade.

    ``top3`` is accepted for a stable public signature and JSON schema, but the
    grade thresholds intentionally use only entropy and margin.
    """
    if entropy is None or margin is None or top3 is None:
        return "未知"
    if entropy < 0.35 and margin > 0.20:
        return "高可信"
    if entropy < 0.60 and margin > 0.08:
        return "中可信"
    return "低可信"


def compute_all_metrics(probabilities: List[float]) -> Dict[str, object]:
    """Compute all Chapter 4 report-only confidence metrics.

    Empty probability input returns JSON-friendly ``None`` values and the
    confidence level ``未知``.
    """
    if not probabilities:
        return {
            "normalized_entropy": None,
            "probability_margin": None,
            "top3_concentration": None,
            "confidence_level": "未知",
        }

    entropy = normalized_entropy(probabilities)
    margin = probability_margin(probabilities)
    top3 = topk_concentration(probabilities, k=3)
    return {
        "normalized_entropy": round(entropy, 6),
        "probability_margin": round(margin, 6),
        "top3_concentration": round(top3, 6),
        "confidence_level": confidence_level(entropy, margin, top3),
    }
