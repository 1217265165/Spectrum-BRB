# -*- coding: utf-8 -*-
"""Report the completed reliability check, without changing its selected model."""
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
    verification=read_json(study/'verification.json');assert verification['status']=='passed'
    # This report describes the completed, gated-negative study, not an anticipated result.
    assert not freeze['gate_passed']
    source=read_json(run/'protocol.json')['source'];initial=source['objective']
    records=[];runs=[]
    for seed in [20261103,20261104,20261105]:
        rows=read_jsonl(run/f'runs/{seed}/candidates.jsonl');chosen=read_json(run/f'runs/{seed}/selected.json')
        new=pd.DataFrame(rows[1:]);records+=rows[1:]
        runs.append(dict(seed=seed,new_candidates=len(new),feasible_candidates=int(new.feasible.sum()),
            selected_evaluation=chosen['evaluation'],selected_objective=chosen['objective'],
            objective_delta=chosen['objective']-initial,Top1_percent=100*chosen['Top1'],Top3_percent=100*chosen['Top3'],
            kappa_amplitude=chosen['kappa'][0],kappa_frequency=chosen['kappa'][1],kappa_reference=chosen['kappa'][2],
            kappa_displacement=chosen['coordinate_displacement'],projection_percent=100*chosen['projection_rate']))
    df=pd.DataFrame(records);table=pd.DataFrame(runs);table.to_csv(study/'all_runs.csv',index=False)
    keys=['seed','generation','evaluation','Top1_hits','Top3_hits','objective','empirical','rank_loss','R_kappa',
          'weighted_kappa','coordinate_displacement','feasible','projected']
    df[keys].to_csv(study/'candidate_metrics.csv',index=False)
    counts=df.groupby(['Top1_hits','Top3_hits']).size().reset_index(name='candidate_count')
    counts.to_csv(study/'observed_hit_combinations.csv',index=False)
    feasible_improved=df.feasible&((df.Top1_hits>294)|(df.Top3_hits>406))
    winner=freeze['selected'];effects={r['group']:r for r in verification['score_effects']}
    analysis=dict(new_candidates=len(df),feasible_candidates=int(df.feasible.sum()),
        feasible_hit_improvements=int(feasible_improved.sum()),observed_hit_combinations=counts.to_dict('records'),
        selected_seed=winner['seed'],selected_evaluation=winner['evaluation'],selected_kappa=winner['kappa'],
        initial_objective=initial,selected_objective=winner['objective'],objective_delta=winner['objective']-initial,
        empirical_delta=winner['empirical']-source['empirical'],
        weighted_rank_delta=winner['weighted_rank']-source['weighted_rank'],weighted_kappa=winner['weighted_kappa'],
        retained_development_Top1_percent=157/240*100,retained_development_Top3_percent=207/240*100,
        development_evaluated=False,new_localization_improvement=False,score_effects=verification['score_effects'])
    write_json(study/'analysis.json',analysis)
    shown=table[['seed','selected_evaluation','Top1_percent','Top3_percent','kappa_reference','objective_delta','projection_percent']].copy()
    shown.columns=['种子','选定候选','训练Top-1/%','训练Top-3/%','参考电平κ','目标变化','投影/%']
    for k in ['训练Top-1/%','训练Top-3/%','投影/%']:shown[k]=shown[k].map(lambda v:f'{v:.2f}')
    shown['参考电平κ']=shown['参考电平κ'].map(lambda v:f'{v:.8f}')
    shown['目标变化']=shown['目标变化'].map(lambda v:f'{v:.3e}')
    effect_table=pd.DataFrame(verification['score_effects'])
    effect_table.to_csv(study/'score_effects.csv',index=False)
    active=pd.DataFrame(verification['active_support']);active.to_csv(study/'active_support.csv',index=False)
    performance=pd.read_csv(run/'performance.csv')
    brief=performance[['group','seed','Top1_percent','Top3_percent','MRR']].copy()
    brief['group']=brief.group.map({'SupportInitial':'上一版支持修正','FixedReliability':'固定可靠性修正','Reliability':'P-CMA-ES可靠性学习'})
    brief.columns=['组别','种子','训练Top-1/%','训练Top-3/%','MRR']
    for key in ['训练Top-1/%','训练Top-3/%']:brief[key]=brief[key].map(lambda x:f'{x:.2f}')
    brief.MRR=brief.MRR.map(lambda x:f'{x:.6f}')
    conclusion='本轮已完成实现、三个种子的P-CMA-ES搜索及完整复算，但未获得新的定位收益。训练门槛未通过，未进行新的开发评价；保留上一版开发Top-1为65.42%、Top-3为86.25%的配置。'
    fixed=effects['FixedReliability'];selected=effects['SelectedReliability']
    body=f'''# 训练支持可靠性修正的受控验证

{conclusion}

## 一页结论

1. 本轮实际学习的是三个子网共享的间隙可靠性系数κ，P-CMA-ES完成3×80×12=2880个新候选搜索。没有更换评分器、生成数据或参考区间。
2. 三个种子均选中非零参数，但Top-1、Top-3和MRR未提高。按训练规则选中种子{winner['seed']}的候选{winner['evaluation']}，κ={winner['kappa']}。目标仅降低{initial-winner['objective']:.3e}，不能作为定位收益。
3. 固定κ=1时，{fixed['score_changed_samples']}条训练样本的模块分数变化，最大变化为{fixed['max_score_change']:.6g}；完整候选排序变化{fixed['full_ranking_changed']}条，首位变化{fixed['first_changed']}条，前三集合变化{fixed['top3_set_changed']}条。这直接区分了“参数确实作用”与“排名是否改善”。
4. 全部2880个新候选中，同时保持两项训练命中且至少增加一项的候选数为{analysis['feasible_hit_improvements']}。训练晋级条件未满足，没有打开开发特征或测试集，没有扩大系数范围继续试验。
5. 当前证据不支持采用这一新增修正。原有开发收益继续保留：相对第三章基线，Top-1增加2条、Top-3增加7条；这不是本轮新增的收益。

## 三组对照与全部种子

{table_md(brief)}

所有行均对应同一480条异常训练OOF样本；三个种子不是1440条独立样本。固定κ=1未参与搜索和跨种子选择。第三章初值为训练Top-1 57.92%、Top-3 82.29%，不能与240条开发百分比直接横比。

{table_md(shown)}

原先验及灵敏度偏移均为0；表中的κ为本轮新参数，不能与旧19槽位偏移混为一谈。投影触发率分母为每个种子的960个新采样候选，并非最终参数越界率。

## 方法与来源

对已有间隙g保持端点与参考尺度，在相应训练参考集合中逐个删除一条观测，重新执行同一间隙检测。c_g定义为原间隙中点仍落在检测间隙内的比例。它表示检测稳定性，不是故障概率或经专家标定的信度。

```text
c_g = mean_i I(midpoint(g) belongs to a gap detected after deleting reference i)
log(mu_new) = log(mu_original) - eta_s * sum_g([1-kappa_s*(1-c_g)] * G_g(x))
0 <= kappa_s <= 1
J_new = J_original + frozen_R_rho_eta + 0.001*mean(kappa^2)
```

ρ、η来自上一版训练选定种子20261105，绝不替换为开发指标最高的其他种子。模块先验、灵敏度1.5、温度、路径激活与路径权重均冻结。κ=0复现上一版；c_g=1的稳定间隙不变；κ=1最多将不稳定间隙的惩罚降至c_g倍。没有新增模块特征、偏置或后处理。

结构支持与01/08共享关系沿用原诊断结构；c_g由训练数据估计；删一稳定性定义、κ边界、正则和采样尺度是研究者设置。94条模块—特征—折间隙记录中78条完全稳定、16条不完全稳定，01/08共享记录重复计入，不能视作94次独立实验。

训练比较固定为首位≥294、前三≥406的可行性，继而不可行缺口、目标、候选序号。相同规则用于每代反馈秩和最终选择。跨种子仅比较训练目标及固定种子顺序。初始κ=0，sigma=0.3，坐标尺度1/3，初始边际标准差0.1；投影后评价，原坐标及秩反馈种群。

## 为何没有带来新增收益

{table_md(active)}

上述影响范围仅统计观测实际落入不稳定间隙的模块特征项，而不是所有非零间隙惩罚。先前“63条真实模块存在间隙惩罚”包含稳定间隙，不能当作本轮都能改善的样本数。

本轮选定配置风险不变，加权排序损失变化为{analysis['weighted_rank_delta']:.3e}，新增正则为{analysis['weighted_kappa']:.3e}，合计目标变化为{analysis['objective_delta']:.3e}。这一微小目标改善主要反映连续分数的改变，没有跨过诊断排序边界；固定端点、有限减弱幅度与受影响范围共同限定了本轮修正。不能由这些记录断言整个参数空间都没有更优解，也不能将它解释为训练收益未迁移，因为本轮训练定位本身就没有增加。

相对上一版，固定组及全部训练选定组的Top-1、Top-3恢复、新增错误、净变化均为0。相对第三章的既有训练收益来自原支持修正，不能再次计作κ学习收益。逐模块、子网及失败阶段转移保留在明细中，失败阶段之间的转移不计作恢复。

## 实现核验与数据边界

68项单元测试通过。三个种子共2883条记录（含各自初值）及8649条分折记录复算，投影、目标分项、反馈秩、每步历史选择与跨种子冻结一致。初值、固定κ=1、三个选定配置均通过480条完整入口回放；在线输入只有观测特征。

每折参考稳定性仅用该折400条拟合样本估计，留出200条与拟合集交集为空，其中160条异常样本计入OOF评价。沿用已有合法模型，不重新拟合RF或校准，不称为新嵌套验证。上一版参数及本轮κ都依赖同一OOF数据，因此此处是开发研究的训练选择结果，而非独立泛化证明。

未开展开发或测试评价、未改样本生成机制、未替换正式模型。未增加搜索预算、试第二套边界或挑选另一种子。论文保留原有定位图和结果，只简要补充不采用本项修正的依据，不用重复均值柱图或夸大纵轴展示微小目标变化。

## 交付索引

- [训练前方案](../../docs/support_reliability_next_step.md)
- [冻结协议及代码哈希](experiment/protocol.json)
- [冻结参数](experiment/selection_freeze.json)
- [完整核验](verification.json)
- [全部种子表](all_runs.csv)
- [全部候选指标](candidate_metrics.csv)
- [全部候选分折结果](candidate_fold_metrics.csv)
- [逐样本配对](experiment/paired_samples.csv)
- [模块和子网得失](experiment/grouped_pairs.csv)
- [失败阶段转移](experiment/stage_transitions.csv)
- [参考稳定性](experiment/prepared/gap_persistence.csv)
- [样本隔离索引](experiment/prepared/isolation.json)
- [实现](../../src/spectrum_brb/inference/gap_reliability.py)
- [P-CMA-ES入口](../../scripts/validation/run_gap_reliability.py)
- [单元测试](../../tests/test_gap_reliability.py)

复核归档，不重复搜索：

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.validation.verify_gap_reliability --parent outputs/validation/support_gap --study outputs/archive/experiments/gap_reliability_20261229
```

新实验入口会拒绝覆盖已有目录。不要为再次得到相同结果而重跑归档研究。
'''
    relative_root=Path(os.path.relpath(Path(__file__).resolve().parents[2],study)).as_posix()
    for directory in ['docs','scripts','src']:
        body=body.replace('(../../'+directory+'/', '('+relative_root+'/'+directory+'/')
    (study/'README.md').write_text(body,encoding='utf-8')
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>训练支持可靠性修正核验</title>
<style>body{{max-width:960px;margin:28px auto;padding:0 20px;font-family:SimSun,serif;line-height:1.8;color:#222}}h1{{font-size:24px}}h2{{font-size:18px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:5px 8px;border-bottom:1px solid #ddd;text-align:right}}@media print{{body{{max-width:156mm;margin:0}}}}</style>
<h1>训练支持可靠性修正核验</h1><p>{escape(conclusion)}</p>
<h2>三组对照与全部种子</h2>{brief.to_html(index=False,border=0)}
<p>以上均为480条训练OOF结果。三个种子各960个新候选，初值另计；新增方案不是上一版开发收益的来源。</p>
<h2>实际改变了什么</h2><p>只学习三个子网共享κ，以训练参考删一稳定性减弱不稳定间隙惩罚。上一版ρ、η、先验、灵敏度、温度、门控和路径权重冻结。κ=0完整复现上一版，固定κ=1作为预定对照。</p>
<p>训练选定κ={escape(str(winner['kappa']))}，目标降低{initial-winner['objective']:.3e}，但首位和前三恢复均为0、新增错误均为0。固定κ=1改变{fixed['score_changed_samples']}条样本的分数，完整排名变化{fixed['full_ranking_changed']}条。这是分数改变而非定位改善。</p>
<h2>论文采用决定</h2><p>不采用新增可靠性修正，不评价开发集。继续采用上一版开发65.42% / 86.25%，相对第三章64.58% / 83.33%分别增加2条和7条。保留原有图表，正文仅补充范围明确的未采用说明。</p>
<p><a href="README.md">完整公式、分析与数据索引</a> · <a href="verification.json">完整复算</a> · <a href="all_runs.csv">三个种子</a> · <a href="experiment/paired_samples.csv">逐样本配对</a></p></html>'''
    (study/'report.html').write_text(html,encoding='utf-8')
    print(analysis)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);report(p.parse_args().study)
