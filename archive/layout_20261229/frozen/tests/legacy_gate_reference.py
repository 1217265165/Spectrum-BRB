"""Original gate reference, used only with substituted local distributions."""
from typing import Dict
BOARD_MODULES = {
    "RF板": [
        "[RF板][RF] 输入衰减器组",
        "[RF板][RF] 低频通路固定滤波/抑制网络",
        "[RF板][Mixer1]"
    ],
    "数字中频板": [
        "[数字中频板][IF] 中频放大/衰减链",
        "[数字中频板][ADC] 数字检波与平均",
        "[数字中频板][DSP] 数字增益/偏置校准",
        "[数字中频板][数字IF域] RBW滤波器",
        "[数字中频板][数字IF域] VBW滤波器"
    ],
    "LO/时钟板": [
        "[LO/时钟板][LO1] 合成链",
        "[时钟板][参考域] 10MHz 基准 OCXO",
        "[时钟板][参考分配]"
    ],
    "校准链路": [
        "[校准链路][校准源]",
        "[校准链路][校准路径开关/耦合]",
        "[校准链路][校准表/存储]"
    ],
    "电源板": [
        "[电源板] 电源管理模块"
    ]
}

def hierarchical_module_infer(*args):
    raise RuntimeError("Test must supply local distributions")

def hierarchical_module_infer_soft_gating(
    final_probs: Dict[str, float],
    features: Dict[str, float],
    delta: float = 0.1,
    use_board_prior: bool = True,
) -> Dict:
    """
    Top-2 truncated soft-gating multi-hypothesis module inference.

    Strategy:
      1. Keep only the Top-2 fault-type hypotheses (zero out the rest).
      2. Activate the 2nd hypothesis only when the system-level is genuinely
         uncertain (gap < delta AND 2nd prob > floor).
      3. Renormalize Top-2 probabilities to sum = 1 with a small secondary
         weight floor.
      4. Run BRB module inference for each active hypothesis.
      5. Fuse module probabilities using the renormalized hypothesis weights.

    Parameters
    ----------
    final_probs : dict
        System-level fault type probabilities {fault_type: prob}
    features : dict
        Feature dictionary
    delta : float
        Maximum gap between top-1 and top-2 probabilities to activate
        multi-hypothesis routing.
    use_board_prior : bool
        Whether to use board-level priors

    Returns
    -------
    dict
        {
            "fused_topk": List[{"name": str, "prob": float}],
            "used_fault_hypotheses": List[Tuple[str, float]],
            "per_hypothesis_topk": Dict[str, List],
            "single_hypothesis": bool
        }
    """
    # ── Configuration ──────────────────────────────────────────────────
    # Minimum probability to even consider a fault hypothesis
    _MIN_FAULT_PROB = 0.01
    # Minimum probability for the 2nd hypothesis to be considered
    _TOP2_MIN_PROB = 0.02
    # Minimum fraction of total weight reserved for the 2nd hypothesis
    # when multi-hypothesis is activated (raised from 0.15 to prevent
    # cascade errors when RF system-level prediction is slightly wrong)
    _SECONDARY_WEIGHT_FLOOR = 0.25

    # ── Step 1: Sort fault types, filter out "normal" ──────────────────
    sorted_faults = sorted(final_probs.items(), key=lambda x: x[1], reverse=True)
    fault_hypotheses = [
        (ft, p) for ft, p in sorted_faults
        if ft != "normal" and p > _MIN_FAULT_PROB
    ]

    if not fault_hypotheses:
        all_modules = []
        for board_modules in BOARD_MODULES.values():
            all_modules.extend(board_modules)
        uniform_prob = 1.0 / len(all_modules) if all_modules else 0.0
        topk = [{"name": m, "prob": uniform_prob} for m in all_modules[:5]]
        return {
            "fused_topk": topk,
            "used_fault_hypotheses": [],
            "per_hypothesis_topk": {},
            "single_hypothesis": True,
        }

    # ── Step 2: Top-2 truncation with delta-gated activation ──────────
    top1_ft, top1_prob = fault_hypotheses[0]

    use_top2 = False
    top2_ft, top2_prob = None, 0.0
    if len(fault_hypotheses) >= 2:
        top2_ft, top2_prob = fault_hypotheses[1]
        # Top-2 truncation: always activate the 2nd hypothesis when its
        # probability exceeds the minimum floor.  This prevents a single
        # high-confidence (but possibly wrong) system prediction from
        # completely silencing the alternative fault-type subgraph.
        if top2_prob > _TOP2_MIN_PROB:
            use_top2 = True

    # ── Step 3: Run BRB module inference per hypothesis ────────────────
    per_hypothesis_topk = {}
    per_hypothesis_probs = {}

    probs_1 = hierarchical_module_infer(top1_ft, features, use_board_prior)
    per_hypothesis_probs[top1_ft] = probs_1
    sorted_1 = sorted(probs_1.items(), key=lambda x: x[1], reverse=True)
    per_hypothesis_topk[top1_ft] = [{"name": m, "prob": p} for m, p in sorted_1[:5]]

    if use_top2 and top2_ft:
        probs_2 = hierarchical_module_infer(top2_ft, features, use_board_prior)
        per_hypothesis_probs[top2_ft] = probs_2
        sorted_2 = sorted(probs_2.items(), key=lambda x: x[1], reverse=True)
        per_hypothesis_topk[top2_ft] = [{"name": m, "prob": p} for m, p in sorted_2[:5]]

        # ── Step 4: Top-2 renormalized weighted fusion ─────────────────
        raw_total = top1_prob + top2_prob
        if raw_total > 0:
            raw_w2_ratio = top2_prob / raw_total
        else:
            raw_w2_ratio = 0.5

        # Apply a small floor so the 2nd hypothesis is not negligible
        effective_w2_ratio = max(raw_w2_ratio, _SECONDARY_WEIGHT_FLOOR)
        effective_w1_ratio = 1.0 - effective_w2_ratio

        all_modules = set(probs_1.keys()) | set(probs_2.keys())
        fused_probs = {}
        for m in all_modules:
            p1 = probs_1.get(m, 0.0)
            p2 = probs_2.get(m, 0.0)
            fused_probs[m] = effective_w1_ratio * p1 + effective_w2_ratio * p2

        used_hypotheses = [(top1_ft, top1_prob), (top2_ft, top2_prob)]

        # ── Step 5: Diversity guarantee ───────────────────────────────
        # When multi-hypothesis is active, ensure the best module from
        # the SECONDARY hypothesis has a minimum presence in the fused
        # top-3.  Only apply when the primary hypothesis has more than
        # 3 modules (otherwise all primary modules already fit in
        # top-3 and adding a secondary module would displace one).
        h1_module_count = sum(1 for p in probs_1.values() if p > 0)
        if h1_module_count > 3:
            top_h2_mod = max(probs_2.items(), key=lambda x: x[1])[0]
            fused_sorted_vals = sorted(fused_probs.values(), reverse=True)
            if len(fused_sorted_vals) >= 3:
                third_val = fused_sorted_vals[2]
                if fused_probs[top_h2_mod] < third_val:
                    fused_probs[top_h2_mod] = third_val + 1e-9
    else:
        fused_probs = probs_1
        used_hypotheses = [(top1_ft, top1_prob)]
    
    # Sort and get top-K
    sorted_fused = sorted(fused_probs.items(), key=lambda x: x[1], reverse=True)
    fused_topk = [{"name": m, "prob": p} for m, p in sorted_fused[:10]]
    
    return {
        "fused_topk": fused_topk,
        "used_fault_hypotheses": used_hypotheses,
        "per_hypothesis_topk": per_hypothesis_topk,
        "single_hypothesis": not use_top2,
    }
