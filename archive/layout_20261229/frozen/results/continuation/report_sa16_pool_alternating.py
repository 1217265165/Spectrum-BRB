# -*- coding: utf-8 -*-
"""Package the fixed warm-start continuation; no selection changes."""
from pathlib import Path
import sys
import base64
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'Output/sa16_histgb_mechanisms_20261108_192155/qa_dependencies'))
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
import markdown
from audit_panel_alignment import require_matplotlib_panel_alignment
from tools import run_sa16_rule_pcma as io
from tools import run_sa16_pool_alternating as run
from tools.report_sa16_pool_sensitivity import pct, table as source_table

NAMES={'Baseline':'第三章基线','PoolOnly':'昨日仅聚合学习','PoolSensitivity':'昨日同步联合学习',
       'WarmJoint':'本次热启动同步学习','Alternating':'本次热启动交替学习'}


def table(headers,rows): return source_table(headers,rows)+'\n'


def plot(out):
    dest=out/'figures'; dest.mkdir(exist_ok=True)
    io.dump(dest/'figure_contract.json',dict(question='Did matched continuation find a lower feasible training objective?',
        claim='Joint updates improve training objectives; the training-selected alternating run retains its warm start.',
        archetype='quantitative grid',backend='Python/matplotlib',width_mm=170,height_mm=72,
        panels='Three prescribed seeds shown individually, not independent samples; all 80 generations for both arms.',
        uncertainty='No band; actual separate runs. Same objective and common axes.',exclusions=0,
        font_floor_pt=8,formats=['SVG','PDF','PNG600'],source='search_data.csv'))
    plt.rcParams.update({'font.family':['Times New Roman','SimSun','Arial'],'font.size':9,
        'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False,'legend.frameon':False})
    fig,axes=plt.subplots(1,3,figsize=(170/25.4,72/25.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.99,bottom=.24,top=.77,wspace=.2)
    data=[]
    for j,(ax,seed) in enumerate(zip(axes,[20261103,20261104,20261105])):
        for arm,color,ls in [('WarmJoint','#7596b7','-'),('Alternating','#244f79','--')]:
            rows=io.jl(out/'runs'/f'{arm}_{seed}'/'search_updates.jsonl')
            ax.plot([r['generation'] for r in rows],[r['min_sampled_objective'] for r in rows],color=color,lw=.55,alpha=.4)
            ax.plot([r['generation'] for r in rows],[r['selected_objective'] for r in rows],color=color,lw=1.15,ls=ls,
                    label='同步：历史选定' if arm=='WarmJoint' else '交替：历史选定')
            data.extend(dict(seed=seed,arm=arm,**{k:r[k] for k in ['generation','block','min_sampled_objective','selected_objective','initial_objective','warm_objective']}) for r in rows)
        ax.axhline(rows[0]['initial_objective'],color='.45',ls=':',lw=.7,label='第三章初值')
        ax.axhline(rows[0]['warm_objective'],color='.6',ls='-.',lw=.65,label='延续起点')
        ax.set(xlim=(1,80),xticks=[20,40,60,80],xlabel='代数')
        ax.set_title(f'({chr(97+j)}) 种子{seed}',pad=6)
        ax.grid(axis='y',color='.88',ls=':',lw=.4)
    axes[0].set_ylabel('联合目标（越小越好）')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,1.02),ncol=2)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(dest/'search.alignment.json'),strict=True)
    for ext in ['svg','pdf']:
        fig.savefig(dest/f'search.{ext}',bbox_inches='tight',pad_inches=.025)
    fig.savefig(dest/'search.png',dpi=600,bbox_inches='tight',pad_inches=.025)
    fig.savefig(dest/'search_preview.png',dpi=300,bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
    io.csv(dest/'search_data.csv',data)


def render(out,stem,md):
    (out/f'{stem}.md').write_text(md,encoding='utf-8')
    body=markdown.markdown(md,extensions=['tables','fenced_code'])
    body=body.replace('src="figures/search.png"','src="data:image/svg+xml;base64,'+base64.b64encode((out/'figures/search.svg').read_bytes()).decode()+'"')
    css='body{max-width:175mm;margin:24px auto;padding:0 14px;color:#222;font:16px/1.8 "Times New Roman",SimSun,serif}h1{font-size:25px}h2{font-size:20px}h3{font-size:17px}table{border-collapse:collapse;width:100%;font-size:12px;line-height:1.5;margin:12px 0;border-top:1px solid #333;border-bottom:1px solid #333}td,th{padding:5px;text-align:center}th{border-bottom:1px solid #999}img{width:100%;height:auto}a{color:#315b85}code{font-size:12px;overflow-wrap:anywhere}@media print{body{max-width:none;font-size:11pt}table{break-inside:avoid}}'
    (out/f'{stem}.html').write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>昨日聚合方案的受控延续</title><style>'+css+'</style></head><body>'+body+'</body></html>',encoding='utf-8')


def main(out):
    v=io.readj(out/'verification.json');done=io.readj(out/'completed.json')
    m=pd.read_csv(out/'performance.csv');pairs=pd.read_csv(out/'paired_group_summary.csv')
    freeze=io.readj(out/'selection_freeze.json');seed=freeze['selected_seeds']['Alternating']
    selected=io.readj(out/'runs'/f'Alternating_{seed}'/'selected.json')
    older=io.jl(out/f'development_PoolOnly_{seed}_predictions.jsonl')
    newer=io.jl(out/f'development_Alternating_{seed}_predictions.jsonl')
    differences=[]
    lookup={r['sample_id']:r for r in older}
    for r in newer:
        a=lookup[r['sample_id']]
        differences.append(dict(sample_id=r['sample_id'],truth=r['truth'],
            score_error=float(np.max(np.abs(np.array(r['probabilities'])-a['probabilities']))),
            same_ranking=r['ranking']==a['ranking'],same_Top1=r['Top1']==a['Top1'],same_Top3=r['Top3']==a['Top3']))
    assert all(r['score_error']==0 and r['same_ranking'] for r in differences)
    io.csv(out/'versus_yesterday_exact.csv',differences)
    rows=[];detail=[]
    for arm in run.ARMS:
        for s in [20261103,20261104,20261105]:
            r=io.readj(out/'runs'/f'{arm}_{s}'/'selected.json')
            tr=m[(m.group==arm)&(m.seed==s)&(m.scope=='TrainingOOF')].iloc[0]
            de=m[(m.group==arm)&(m.seed==s)&(m.scope=='Development')].iloc[0]
            hist=io.jl(out/'runs'/f'{arm}_{s}'/'candidates.jsonl')
            warm=hist[1]
            detail.append(dict(group=arm,seed=s,selected=bool(tr.selected),selected_evaluation=r['evaluation'],
                warm_objective=warm['objective'],final_objective=r['objective'],updated=r['updated_over_warm'],
                projection_rate=r['projection_rate'],feasible_new=sum(x['feasible'] for x in hist[2:]),
                better_than_warm=sum(x['feasible'] and x['objective']<warm['objective'] for x in hist[2:])))
            rows.append([NAMES[arm],s,'是' if tr.selected else '否','更新' if r['updated_over_warm'] else '保留延续起点',
                         pct(tr.Top1),pct(tr.Top3),pct(de.Top1),pct(de.Top3),pct(r['projection_rate'])])
    io.csv(out/'seed_search_summary.csv',detail)
    plot(out)
    md='''# 昨日聚合方案的受控延续

**已经沿昨日的聚合强度与灵敏度方案完成六次P-CMA-ES延续搜索，没有更换评分模型，但没有取得新增定位收益。** 交替方案按训练目标选中的配置仍是昨日仅聚合方案：Top-1为64.17%，Top-3为85.83%。它相对昨日同步联合方案增加1条首位、2条前三命中，但这些命中昨日已经存在，不能作为本次的新收益。第四章底稿及正式模型保持不变。

## 1. 训练分析与唯一修订

先在同一480条异常训练OOF上，将昨日三个联合配置拆为仅聚合变化、仅灵敏度变化及两者联合。保持每个配置的原数值，不再拟合参数。单独保留聚合变化时，幅度首位分别由145条降至136、123、123条；恢复对应灵敏度后为142、141、141条。这个拆分证明两类参数存在样本排序层面的补偿，但不能单凭它确定开发损失的原因。

因此，本次只检验**分块交替更新**：沿用昨日各个种子按训练规则选出的仅聚合配置，奇数代学习三个灵敏度，偶数代学习三个聚合强度。每代其他坐标固定为当时历史选定配置；两套三维CMA分布各更新40次。同步对照从完全相同的逐种子配置起步，每代同时学习六维。两组均为80代、每代12个新候选，三个种子共5760个新候选。

这是一项投影CMA-ES的分块求解变体，不是新的模块评分、分类器、后处理或保护条件。只在训练目标严格改善且原总体双指标可行时接纳参数。热启动之前的历史搜索成本另列，不将本次与昨日结果写成相同总预算下的求解器优越性证明。

## 2. 保持不变的推理与目标

对原参考区间产生的匹配度mu，沿用：

`p_r = 1-rho_r; E_m = 1+3*(mean_j mu_mj^p_r)^(1/p_r)`。

p为0采用几何均值极限；rho为0直接使用原算术均值。原先验乘E的gamma次幂后，依次经过原下限、归一化、温度及路径混合，直接输出完整排序。rho范围[0,1]、gamma范围[0.1,5]，16个先验固定为1。参考量、模块映射、01/08共享证据、门控、路径权重、温度及ID并列规则全部不变。

`J = 1-BalAcc + 0.1*mean(max(0,0.1+max_wrong(P)-P_true)) + 0.001*sum_r(gamma_r-1.5)^2 + 0.001*mean_r(rho_r^2)`。

先验固定使原先验正则项为零。正则中心仍是第三章配置，未随热启动改变。可行条件仍为训练首位不少于278条、前三不少于395条；可行者按J升序，不可行者先按归一化命中缺口再按J，完全并列保留更早候选。各代更新、历史最优及跨种子选择均沿用这一规则。没有加入子网逐项不退化、最弱折优先或首位锁定。

全局步长0.3，聚合及灵敏度初始边际标准差分别为0.1、0.3；评价使用投影后参数，CMA更新使用原采样坐标和代内比较秩。结构约束来自原模块映射、证据适用关系及绑定；数值边界、正则系数和交替更新顺序属于研究设置，不称为专家新标定。

## 3. 定位对照

下表均为训练规则选定配置，不使用开发成绩选种子。昨日两组复用归档并逐样本校验；本次两组全部种子冻结后统一完整入口评价。

'''
    md+=table(['方法','Top-1/%','Top-3/%','MRR'],[[NAMES[r.group],pct(r.Top1),pct(r.Top3),f'{r.MRR:.6f}'] for r in m[(m.scope=='Development')&m.selected].itertuples()])
    md+='''交替方案240条开发样本的完整分数和排序均与昨日仅聚合配置完全一致，已保存逐样本精确差异表。没有将相同汇总指标误认作相同输出。它既没有超过昨天的最好已归档覆盖，也未满足首位保持条件，更未达到超过90%的挑战目标。

## 4. 全部运行与训练搜索

'''
    md+=table(['方式','种子','训练选中','参数处理','训练Top-1/%','训练Top-3/%','开发Top-1/%','开发Top-3/%','投影触发/%'],rows)
    md+='''所有种子均保留。交替组20261103和20261105获得了较低训练目标的新参数，20261104保留热启动参数；跨种子按训练J最终选择20261104。同步组训练首位均达60.42%，但开发首位仍下降，说明在本次对照中继续降低训练目标没有解决该损失。投影触发率以每次960个新候选为分母，不代表投影带来了准确率收益。

![同一目标下的两种延续搜索](figures/search.png)

图1　每个子图对应一个预定种子。浅细线为各代新采样候选的最小J，粗实线及虚线为按可行性规则保留的同步及交替历史配置；水平点线为第三章初值，点划线为该种子的延续起点。无平滑、无置信区间；三个种子不作独立样本量。

## 5. 收益与损失从哪里来

'''
    ps=pairs[(pairs.scope=='Development')&(pairs.seed==seed)&(pairs.group=='all')&pairs.contrast.str.startswith('Alternating_vs_')]
    mapping={'Baseline':'第三章基线','PoolOnly':'昨日仅聚合','PoolSensitivity':'昨日联合','WarmJoint':'本次同步对照'}
    md+=table(['交替方案相对','首位恢复/条','首位新增错误/条','首位净变/条','前三恢复/条','前三新增错误/条','前三净变/条'],
        [[mapping[r.contrast.split('_vs_')[1]],r.recovered1,r.new_error1,r.net1,r.recovered3,r.new_error3,r.net3] for r in ps.itertuples()])
    md+='''相对第三章，前三恢复8条、新增错误2条，净增6条；首位恢复2条、新增错误3条，净减1条。这些都是昨日仅聚合配置的既有得失，不是交替更新新增的收益。

参考电平子网贡献全部恢复：衰减器前三增加2条、校准源增加6条，衰减器首位增加2条。幅度子网仍损失3条首位和2条前三：本振混频组件首位减少2条、前三减少1条，数字放大器首位及前三各减少1条。频率子网不变。共享观测的衰减器与校准源进入前三不能解释为已经获得独立辨识能力。完整16模块及失败阶段转移均见配对文件，失败转为另一类失败未计作恢复。

## 6. 本次闭环的结论

P-CMA-ES实际完成了采样、投影、完整模块推理、目标评价与分布更新；并非只替换报告文字。交替更新检验了聚合与灵敏度同步移动的影响，但按预定训练规则最终没有选择优于昨日仅聚合方案的新配置。因此，证据只支持“此次求解调整没有带来新增收益”，不支持将其作为有效改进替换昨天的第四章，也不支持断言整个参数空间没有更优解。

不读取测试集、不覆盖历史输出、不修改Word或正式模型。开发集已多次用于方法研究，本次不构成独立测试。冻结预算结束后未追加目标、边界、种子或其他评分器。

## 7. 可复核交付

- [冻结协议](protocol.json)、[参数及种子冻结](selection_freeze.json)
- [训练耦合拆分](training_coupling_audit.jsonl)、[逐种子搜索统计](seed_search_summary.csv)
- [总体性能](performance.csv)、[三折表现](fold_metrics.csv)
- [逐样本配对](paired_predictions.csv)、[子网与16模块汇总](paired_group_summary.csv)、[阶段转移](stage_transitions.csv)
- [与昨日配置逐样本精确比较](versus_yesterday_exact.csv)、[独立复算](verification.json)
- [搜索图SVG](figures/search.svg)、[PDF](figures/search.pdf)、[600 dpi PNG](figures/search.png)、[绘图数据](figures/search_data.csv)
- [运行脚本](run_sa16_pool_alternating.py)、[独立验证脚本](verify_sa16_pool_alternating.py)、[绘图与报告脚本](report_sa16_pool_alternating.py)、[单元测试](test_sa16_pool_alternating.py)

运行入口依次为脚本的prepare、train及finish阶段；归档已完成，不应为查看结果重复启动搜索。全部六次运行的候选、投影坐标、求解器秩及更新轨迹位于runs目录。历史热启动分别来源于昨日各自种子的训练选定点，未使用其开发表现作选择。
'''
    for p in [Path(__file__),ROOT/'tools/verify_sa16_pool_alternating.py']:
        shutil.copy2(p,out/p.name)
    render(out,'report',md)
    summary='''# 本次延续结论

已完成：昨日同一聚合公式、六维参数和目标下的热启动同步/交替P-CMA-ES对照，六次运行、5760个新候选。

**没有取得新增定位收益。** 训练选定的交替配置仍是昨日仅聚合点，开发Top-1为64.17%，Top-3为85.83%；240条完整分数和排序逐样本一致。相对第三章仍为首位净减1条、前三净增6条。相对昨日联合组的较好数字来自保留已有配置，不是本次新学习的功劳。

训练分解证实聚合和灵敏度有补偿关系；交替更新并未解决幅度子网损失，不能据此宣称求解方式有效。参考电平前三恢复8条，幅度新增2条前三错误；首位为参考电平恢复2条、幅度新增3条错误。频率不变。

昨天的第四章底稿不替换。本次代码、协议、搜索记录和配对分析独立保存，不将一次无新增收益的延续包装成新版有效方法。

[完整对照与图件](report.html)
'''
    render(out,'conclusion',summary)
    io.dump(out/'delivery.json',dict(primary_new_gain=False,exact_same_as_archived_pool_only=True,
        yesterday_chapter_unchanged=True,experimental_contrast_module_not_imported=True,
        verified_candidates=v['new_candidates'],complete=True))
    print('REPORTED',out)


if __name__=='__main__': main(Path(sys.argv[1]))
