# -*- coding: utf-8 -*-
"""Publish a completed support-gap study; selections come only from its freeze."""
import argparse
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from spectrum_brb.io import read_json, read_jsonl, write_json
from spectrum_brb.visualization.chapters import export
from spectrum_brb.evaluation.chapters import ranked, paired


def table_md(frame):
    rows=[list(frame.columns)]+frame.astype(str).values.tolist()
    return '\n'.join(['| '+' | '.join(rows[0])+' |','|'+'---|'*len(rows[0])]+
                     ['| '+' | '.join(row)+' |' for row in rows[1:]])


def report(root, study):
    run=study/'experiment';freeze=read_json(run/'selection_freeze.json');winner=freeze['selected'];seed=winner['seed']
    perf=pd.read_csv(run/'performance.csv');dev=perf[perf.scope=='development']
    assert seed==20261105
    figures=study/'figures';figures.mkdir(exist_ok=True)
    specs=[('Baseline',0,'固定参数模型'),('ArchivedPool',20261104,'原聚合学习'),
           ('FixedGap',0,'固定间隙修正'),('GapLearned',seed,'间隙与聚合P-CMA-ES')]
    main=pd.DataFrame([dict(方法=name,**dev[(dev.group==g)&(dev.seed==s)].iloc[0].to_dict()) for g,s,name in specs])
    main[['方法','Top1_hits','Top3_hits','Top1_percent','Top3_percent','MRR']].to_csv(study/'main_results.csv',index=False,encoding='utf-8-sig')
    allseeds=[]
    for s in [20261103,20261104,20261105]:
        r=read_json(run/f'runs/{s}/selected.json');v=dev[(dev.group=='GapLearned')&(dev.seed==s)].iloc[0]
        allseeds.append({'种子':str(s)+('*' if s==seed else ''),'训练Top-1/%':f'{r["Top1"]*100:.2f}',
            '训练Top-3/%':f'{r["Top3"]*100:.2f}','训练目标':f'{r["objective"]:.6f}',
            '开发Top-1/%':f'{v.Top1_percent:.2f}','开发Top-3/%':f'{v.Top3_percent:.2f}',
            'MRR':f'{v.MRR:.4f}','投影/%':f'{r["projection_rate"]*100:.2f}'})
    allseeds=pd.DataFrame(allseeds);allseeds.to_csv(study/'all_seed_results.csv',index=False,encoding='utf-8-sig')
    short=main[['方法','Top1_percent','Top3_percent','MRR']].copy()
    short.columns=['方法','Top-1/%','Top-3/%','MRR']
    for key in ['Top-1/%','Top-3/%']:short[key]=short[key].map(lambda x:f'{x:.2f}')
    short.MRR=short.MRR.map(lambda x:f'{x:.4f}')
    rows=read_jsonl(run/f'predictions/development_GapLearned_{seed}_predictions.jsonl')
    base=read_jsonl(run/'predictions/development_Baseline_0_predictions.jsonl')
    fixed=read_jsonl(run/'predictions/development_FixedGap_0_predictions.jsonl')
    comparisons=paired(ranked(pd.DataFrame(fixed)),ranked(pd.DataFrame(rows)),'learned vs fixed gap')
    pd.DataFrame(comparisons).to_csv(study/'learning_vs_fixed_pairs.csv',index=False)
    def stage(r):
        if r['Top3']:return 'hit'
        if r['route_excluded']:return 'route_excluded'
        return 'local_failure' if r['local_failure'] else 'cross_failure'
    indexed={r['sample_id']:r for r in base}
    transitions=pd.crosstab(pd.Series([stage(indexed[r['sample_id']]) for r in rows],name='baseline'),
                            pd.Series([stage(r) for r in rows],name='learned'))
    transitions.to_csv(study/'failure_stage_transitions.csv')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun','DejaVu Sans'],'font.size':9,
        'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.frameon':False,
        'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False,'path.simplify':False})
    # Keep the original three groups in the thesis and append, never substitute,
    # the fixed/learned support correction. Both axes retain a true zero.
    old=pd.read_csv(root/'outputs/chapters/chapter4/figures/performance_data.csv')
    chart=pd.concat([old[['group','Top1_percent','Top3_percent','MRR']],
                     dev[(dev.group=='FixedGap')|((dev.group=='GapLearned')&(dev.seed==seed))]
                        [['group','Top1_percent','Top3_percent','MRR']]],ignore_index=True)
    assert chart.group.tolist()==['Baseline','PoolOnly','PoolSensitivity','FixedGap','GapLearned']
    labels=['固定\n参数','聚合\n学习','聚合与\n灵敏度','固定间隙\n修正','间隙与\n聚合学习']
    fig,axes=plt.subplots(1,2,figsize=(160/25.4,61/25.4))
    fig.subplots_adjust(left=.075,right=.99,bottom=.27,top=.97,wspace=.24)
    for i,(ax,key,color) in enumerate(zip(axes,['Top1_percent','Top3_percent'],['#7594be','#dc936d'])):
        y=chart[key].to_numpy();ax.bar(np.arange(5),y,width=.56,color=color,zorder=3)
        for x,v in enumerate(y):ax.annotate(f'{v:.2f}',(x,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
        ax.set(xlim=(-.55,4.55),ylim=(0,105),yticks=[0,20,40,60,80,100],xticks=np.arange(5))
        ax.set_xticklabels(labels,fontsize=8,linespacing=1.2)
        ax.set_ylabel(f'Top-{1 if i==0 else 3} (%)',fontweight='bold',labelpad=4)
        ax.grid(axis='y',color='#d4dae2',lw=.5,ls=(0,(1.5,1)));ax.set_axisbelow(True)
        ax.tick_params(length=3,width=.6,pad=3)
        ax.text(.5,-.31,['(a) 首位定位准确率','(b) 前三候选覆盖率'][i],transform=ax.transAxes,
                ha='center',va='top',fontsize=9)
    chart.to_csv(figures/'figure4_7_data.csv',index=False)
    sources=[run/'performance.csv',run/'selection_freeze.json',root/'outputs/chapters/chapter4/figures/performance_data.csv']
    export(fig,list(axes),figures,'figure4_7',sources)
    fig,axes=plt.subplots(1,2,figsize=(160/25.4,66/25.4))
    fig.subplots_adjust(left=.11,right=.99,bottom=.22,top=.83,wspace=.25)
    series=[]
    for s,color,ls in zip([20261103,20261104,20261105],['#47749d','#cb7950','#6b7078'],['-','--','-.']):
        u=pd.DataFrame(read_jsonl(run/f'runs/{s}/search_updates.jsonl'));u['seed']=s;series.append(u)
        for ax,key in zip(axes,['population_mean_objective','selected_objective']):
            ax.plot(u.generation,u[key],color=color,ls=ls,lw=1,label=str(s),
                    drawstyle='steps-post' if key=='selected_objective' else 'default')
    initial=read_jsonl(run/'runs/20261103/candidates.jsonl')[0]['objective']
    for i,ax in enumerate(axes):
        ax.set(xlim=(1,80),xticks=[1,20,40,60,80],ylim=(.39,.44),yticks=[.39,.40,.41,.42,.43,.44])
        ax.axhline(initial,color='.65',ls=':',lw=.6)
        ax.set_xlabel('迭代代数');ax.set_ylabel('本方案训练目标')
        ax.grid(axis='y',color='.9',ls=':',lw=.5)
        ax.text(.5,-.26,['(a) 每代采样均值','(b) 历史选定配置'][i],transform=ax.transAxes,ha='center',fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=8)
    pd.concat(series).drop(columns=['raw_tell','solver_ranks','mean_before','mean_after']).to_csv(figures/'search_data.csv',index=False)
    export(fig,list(axes),figures,'search', [run/f'runs/{s}/search_updates.jsonl' for s in [20261103,20261104,20261105]])
    for name in ['figure4_7','search']:
        metadata=read_json(figures/(name+'.source.json'))
        metadata['claim']='Completed support-gap experiment; original comparison groups retained; not independent test evidence'
        metadata['training_selected_seed']=seed
        metadata['development_used_for_selection']=False
        write_json(figures/(name+'.source.json'),metadata)
    pairs=pd.read_csv(run/'paired_metrics.csv');p=pairs[(pairs.scope=='development')&(pairs.group=='GapLearned')&(pairs.seed==seed)]
    conclusion=(f'有改善空间，本轮在不更改仿真样本的条件下获得了开发双指标提升。训练规则选定种子{seed}，'
        'Top-1为65.42%，Top-3为86.25%，相对第三章基线分别提高0.83和2.92个百分点；'
        '相对上一版聚合学习分别提高1.25和0.42个百分点。仍未达到Top-3超过90%的挑战目标。')
    body=f'''# 区间内支持修正与P-CMA-ES：一次受控验证

{conclusion}

## 主结果

{table_md(short)}

保持生成器、样本、系统识别、门控、路径权重、先验和灵敏度不变。唯一新增机制是对原参考区间内部的训练无观测间隙降低支持，并用P-CMA-ES联合学习三个子网间隙强度与三个聚合强度。不是邻域库、分类器、路径偏置或首位保护。

固定修正本身已经提高首位和前三；学习版本相对固定修正，前三由84.58%升至86.25%，首位由66.67%降至65.42%。因此，不能把相对第三章的全部增益归于优化器，也不能宣称学习对固定新评分的两项指标都改善。

## 全部种子

{table_md(allseeds)}

星号对应训练目标选定配置。20261103的开发Top-3为87.92%，不是主结果；20261104的开发Top-1最高也不据此回选。三个种子重复评价同一240条开发样本，不是720条独立样本。全部预定运行两项指标均高于原基线。

## 得失与作用

选定配置首位恢复4条、新增2条错误，净增2条；前三恢复8条、新增1条，净增7条。前三收益在幅度子网净增2条、参考电平子网净增5条，频率子网前三保持不变。首位在频率子网净增4条，幅度子网净减2条。各模块及失败阶段转移见配套CSV。

选定rho=[{', '.join(f'{v:.6f}' for v in winner['rho'])}]，eta=[{', '.join(f'{v:.6f}' for v in winner['eta'])}]，次序为幅度、频率、参考电平。坐标位移范数{winner['coordinate_displacement']:.6f}，候选投影触发率{winner['projection_rate']*100:.2f}%。位移和投影描述搜索，不证明投影的独立精度贡献。

## 方法与数据边界

对每个原有特征，仅在相应训练部分查找P10/P90区间内部大于3倍尺度的相邻空隙，最多两个，每段至少5条观测。尺度取正常P90-P10、同子网P90-P10的0.1倍与1e-12中的最大值。三个交叉拟合模型共保留94条模块-特征-折间隙记录，包括共享证据重复记账；不是94次独立实验。

在空隙(a,b)内令d=max(0,min(x-a,b-x))/s，G=0.5*min(d,40)^2，log(mu_new)=log(mu)-eta*G。空隙外保持原证据。继承原聚合、证据幂变换、温度、评分下限和路径混合。rho=eta=0逐样本复现原模型。初值和选定参数的480条训练完整入口、全部固定配置的240条开发完整入口均已核对。

三种子各80代、每代12候选；目标、边界、尺度、选择规则在搜索前冻结。只按训练目标选定配置后评价开发集，没有重新生成、筛除或替换样本，没有读取预留测试集。全部2880个新候选及3个初值、原采样坐标、投影参数和CMA反馈秩保留。

间隙阈值、段数和惩罚系数是研究者设置，不是专家标定。参考分布来自三等级仿真，尚不能推断在连续故障强度或真实故障上仍有同样收益。开发集曾用于历次方法研究；本轮结果不是独立测试成功，不证明P-CMA-ES优于其他求解器。训练参考隔离不等同于嵌套外层验证。

## 图件与来源

![完整定位对照](figures/figure4_7.png)

![本方案三种子的搜索记录](figures/search.png)

搜索图保留全部80代，左侧为12个新候选的目标均值，右侧为训练规则选定配置；水平点线为初值。未平滑、未插值，不用求解器秩充当适应度。本图只比较本方案各种子，不直接比较不同正则结构的目标绝对值。

[冻结协议](experiment/protocol.json) · [配置冻结](experiment/selection_freeze.json) · [全部性能](experiment/performance.csv) · [分折结果](experiment/training_fold_metrics.csv) · [逐样本配对](experiment/paired_samples.csv) · [子网与模块](experiment/grouped_pairs.csv) · [完整入口](experiment/development_full_entry_replay.json) · [独立复算](verification.json)
'''
    (study/'README.md').write_text(body,encoding='utf-8')
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>区间内支持修正与P-CMA-ES</title>
<style>body{{max-width:960px;margin:32px auto;font-family:SimSun,serif;line-height:1.8;padding:0 20px}}h1{{font-size:24px}}h2{{font-size:18px;margin-top:28px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ccc;padding:6px;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;height:auto}}.note{{color:#555}}@media print{{body{{max-width:156mm;margin:0}}}}</style>
<h1>区间内支持修正与P-CMA-ES</h1><p>{escape(conclusion)}</p><h2>主结果</h2>{short.to_html(index=False,escape=True,border=0)}
<p>固定修正已改善首位和前三。学习相对固定修正增加前三覆盖，同时牺牲部分首位，不能把新评分收益全部归于优化器。</p>
<h2>全部预定种子</h2>{allseeds.to_html(index=False,escape=True,border=0)}
<p>*为训练选定配置。87.92%来自另一个种子，不是最终采用值。三个种子均在同一开发集上评价。</p>
<h2>定位与搜索</h2><img src="figures/figure4_7.svg"><img src="figures/search.svg">
<h2>配对得失</h2>{p[['metric','recovered','new_error','net']].to_html(index=False,border=0)}
<p>不修改生成器、标签、样本或正式模型。保留全部2880个候选；预留测试集未读取。该结果为开发评价，不是独立测试，也未证明正则或投影的独立贡献。</p>
<p><a href="README.md">完整说明与公式</a> · <a href="experiment/performance.csv">全部结果</a> · <a href="experiment/paired_samples.csv">逐样本配对</a> · <a href="verification.json">复算记录</a></p></html>'''
    (study/'report.html').write_text(html,encoding='utf-8')
    write_json(study/'publication_values.json',dict(selected_seed=seed,Top1_percent=float(main.iloc[-1].Top1_percent),
        Top3_percent=float(main.iloc[-1].Top3_percent),MRR=float(main.iloc[-1].MRR),
        best_development_seed_not_selected=20261103,formal_model_replaced=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--study',type=Path,required=True);a=p.parse_args();report(a.root,a.study)
