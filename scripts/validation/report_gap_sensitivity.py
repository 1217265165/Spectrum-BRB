# -*- coding: utf-8 -*-
"""Summarize the completed conditional sensitivity study without reselecting."""
import argparse
from html import escape
from pathlib import Path
import os
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json,read_jsonl,write_json
from scripts.validation.report_gap_study import table_md


def report(study):
    run=study/'experiment';freeze=read_json(run/'selection_freeze.json')
    assert not freeze['gate_passed'] and freeze['selected']['evaluation']==0
    initial=freeze['selected'];all_rows=[];runs=[]
    for seed in [20261103,20261104,20261105]:
        rows=read_jsonl(run/f'runs/{seed}/candidates.jsonl')
        new=pd.DataFrame(rows[1:]);selected=read_json(run/f'runs/{seed}/selected.json')
        all_rows.extend(rows[1:])
        runs.append(dict(seed=seed,new_candidates=len(new),new_feasible=int(new.feasible.sum()),
            sampled_min_objective=float(new.objective.min()),selected_objective=selected['objective'],
            selected_evaluation=selected['evaluation'],Top1_percent=100*selected['Top1'],
            Top3_percent=100*selected['Top3'],displacement=selected['displacement'],
            projection_percent=100*selected['projection_rate'],
            sampled_max_Top1_hits=int(new.Top1_hits.max()),sampled_max_Top3_hits=int(new.Top3_hits.max())))
    runs=pd.DataFrame(runs);runs.to_csv(study/'all_runs.csv',index=False)
    d=pd.DataFrame(all_rows)
    joint=d.groupby(['Top1_hits','Top3_hits']).agg(candidate_count=('objective','size'),
        min_objective=('objective','min')).reset_index()
    joint['nondominated_in_observed_new_candidates']=[not np.any(
        (joint.Top1_hits>=r.Top1_hits)&(joint.Top3_hits>=r.Top3_hits)&
        ((joint.Top1_hits>r.Top1_hits)|(joint.Top3_hits>r.Top3_hits))) for r in joint.itertuples()]
    joint.to_csv(study/'observed_hit_combinations.csv',index=False)
    d[['seed','generation','evaluation','Top1_hits','Top3_hits','objective','empirical','rank_loss',
       'R_gamma','weighted_gamma','displacement','feasible','projected']].to_csv(study/'candidate_metrics.csv',index=False)
    feasible=d[d.feasible].sort_values(['objective','seed','evaluation']).iloc[0]
    max3=int(d.Top3_hits.max());max1_at_max3=int(d[d.Top3_hits==max3].Top1_hits.max())
    # Describe sampled alternatives only; no candidate is selected for evaluation here.
    counts=dict(new_candidates=len(d),new_feasible=int(d.feasible.sum()),
        feasible_strict_objective_improvements=int((d.feasible&(d.objective<initial['objective'])).sum()),
        initial_objective=initial['objective'],best_feasible_new_objective=float(feasible.objective),
        feasible_risk_delta=float(feasible.empirical-initial['empirical']),
        feasible_weighted_rank_delta=float(feasible.weighted_rank-initial['weighted_rank']),
        feasible_weighted_gamma_delta=float(feasible.weighted_gamma-initial['weighted_gamma']),
        sampled_max_Top3_hits=max3,max_Top1_hits_at_sampled_max_Top3=max1_at_max3,
        selected_initial_all_seeds=True,development_evaluated=False)
    write_json(study/'analysis.json',counts)
    shown=runs[['seed','new_candidates','new_feasible','sampled_min_objective','selected_objective',
                'Top1_percent','Top3_percent','projection_percent']].copy()
    shown.columns=['种子','新候选数','可行新候选','采样最小目标','选定目标','训练Top-1/%','训练Top-3/%','投影/%']
    for c in ['采样最小目标','选定目标']:shown[c]=shown[c].map(lambda v:f'{v:.6f}')
    for c in ['训练Top-1/%','训练Top-3/%','投影/%']:shown[c]=shown[c].map(lambda v:f'{v:.2f}')
    conclusion='本轮未获得进一步提升。三个预定种子均保留灵敏度初值，未进入新的开发评价；论文继续采用上一版65.42%的Top-1与86.25%的Top-3。'
    body=f'''# 区间支持修正后的灵敏度学习

{conclusion}

## 为什么检验这一小改动

上一版训练选定支持模型有74条Top-3错误，其中56条为真实子网内已进前三、跨路径混合后落出的情况。原灵敏度仍为1.5，因此冻结间隙与聚合参数，只开放原有三个灵敏度，是一个可检验的配套调整。该方案没有改变生成器、样本、规则支持、模块先验、温度、路径权重或并列规则；P-CMA-ES仍承担实际参数学习。

这与此前聚合加灵敏度试验的区别是条件证据模型：本轮包含已冻结的区间内部支持修正，而不是再次运行原区间聚合。同样不能预设增加自由度必然提高准确率。

## 全部运行

{table_md(shown)}

三个种子各80代、每代12个新候选，初值另计。训练Top-1和Top-3必须同时不低于本轮初值61.25%与84.58%，其余按原目标比较。所有运行选定原gamma=[1.5,1.5,1.5]，位移为0。投影触发率描述采样过程，与最终位移是不同量。

## 为什么未被选中

2880个新候选中仅1个同时满足双指标训练要求。它与初值命中数相同，但目标由{initial['objective']:.9f}升至{feasible.objective:.9f}：风险不变，加权排序损失增加{counts['feasible_weighted_rank_delta']:.9f}，灵敏度正则增加{counts['feasible_weighted_gamma_delta']:.9f}。按冻结规则应保留初值，不是参数没有进入推理。

已采样候选的最高训练Top-3为{max3/480*100:.2f}%；达到该前三值的候选中，最高Top-1为{max1_at_max3/480*100:.2f}%，低于初值61.25%。这说明本轮记录中的前三改善伴随首位代价，不能拿它替换满足首位要求的配置。它也不是整个连续参数空间的最优界限。

## 机制与证据边界

固定证据E、均匀先验及正灵敏度时，原始分数至少为1/9，大于0.005评分下限，因此本轮下限不活跃。路径内分布为softmax((gamma/T)log(E))。改变gamma可以改变集中程度与跨路径竞争，但不改变路径内候选次序；它无法纠正18条原有路径内前三失败。真实模块标签只用于训练目标，不进入在线推理。

全部2883条记录（含三个初值）的目标、投影、每代反馈秩和最终选择独立复算；另选训练目标最小的非初值候选进行480条完整入口核验。该诊断候选不用于开发评价或替代训练选定配置。参考模型沿用原三折隔离，未重新拟合，预留测试集未读取。

本轮没有新的开发预测，全部训练选定配置相对本轮初值的恢复、新增错误和净变化均为零。此前开发成绩仍是开发成绩，不因这次训练检查变为独立验证。

## 对论文的处理

保留上一版支持修正与P-CMA-ES组合结果：相对第三章64.58%和83.33%，Top-1与Top-3分别提高0.83和2.92个百分点。只在4.3补充原灵敏度配套寻优的范围、训练停止结果及不采用理由，不改原有结果表、图2-11、图4-6、图4-7或第三章插图。未将未采用的调整写成新方法贡献。

不能由本轮结果断言已经没有任何改善空间；当前证据只不支持继续扩大这一灵敏度搜索。没有追加种子、边界、目标或预算，也没有修改仿真数据以制造改善。

## 复核入口

- [训练前协议](../../docs/gap_sensitivity_protocol.md)
- [机器协议与代码哈希](experiment/protocol.json)
- [训练配置冻结](experiment/selection_freeze.json)
- [全部运行表](all_runs.csv)
- [候选指标](candidate_metrics.csv)
- [已观察命中组合](observed_hit_combinations.csv)
- [三折结果](experiment/fold_metrics.csv)
- [逐样本配对](experiment/paired_samples.csv)
- [子网与模块配对](experiment/grouped_pairs.csv)
- [完整复算](verification.json)

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.validation.verify_gap_sensitivity --parent outputs/validation/support_gap --run outputs/archive/experiments/gap_sensitivity_20261229/experiment --output outputs/validation/checks/gap_sensitivity_verification.json
```

`scripts/validation/run_gap_sensitivity.py`为显式新实验入口；复核归档用上述verify入口，不重复搜索。
'''
    relative_root=Path(os.path.relpath(Path(__file__).resolve().parents[2],study)).as_posix()
    body=body.replace('(../../docs/', '('+relative_root+'/docs/')
    (study/'README.md').write_text(body,encoding='utf-8')
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>区间支持修正后的灵敏度学习</title>
<style>body{{max-width:920px;margin:32px auto;padding:0 20px;font-family:SimSun,serif;line-height:1.85}}h1{{font-size:24px}}h2{{font-size:18px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:7px;border-bottom:1px solid #ccc;text-align:right}}@media print{{body{{max-width:156mm}}}}</style>
<h1>区间支持修正后的灵敏度学习</h1><p>{escape(conclusion)}</p>
<h2>全部预定运行</h2>{shown.to_html(index=False,border=0)}
<p>训练初值为61.25%与84.58%。2880个新候选中只有1个满足两项命中条件，但目标更差；三个种子均保留原gamma=1.5。</p>
<h2>实验能说明什么</h2><p>在固定区间修正和聚合之后，原灵敏度可以改变跨路径竞争，却未找到守住首位与前三且改善目标的更新。不能据此断言整个参数空间没有更优解。未追加搜索或评价开发集。</p>
<h2>保留的论文结果</h2><p>仍采用上一版开发Top-1为65.42%、Top-3为86.25%，不把本次无新增收益写成改进。第三章基线为64.58%与83.33%。图件和数据不替换。</p>
<p><a href="README.md">完整公式、解释与数据索引</a> · <a href="verification.json">独立复算</a> · <a href="all_runs.csv">全部运行表</a></p></html>'''
    (study/'report.html').write_text(html,encoding='utf-8')
    print(counts)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    report(p.parse_args().study)
