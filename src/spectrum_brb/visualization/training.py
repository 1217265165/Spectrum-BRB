"""Reproduce the thesis population-mean curve without modifying the thesis.

The two lines summarize all 5760 sampled candidates from six archived runs.
Shading is sample SD across three seed-wise means, not a confidence interval.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from spectrum_brb.io import read_jsonl, write_json, digest

GROUPS=[('PoolOnly','controls','仅聚合学习'),('PoolSensitivity','runs','聚合与灵敏度联合学习')]
SEEDS=[20261103,20261104,20261105]


def render(root,output):
    output.mkdir(parents=True,exist_ok=False)
    rows,initials,sources=[],[],[]
    for group,folder,_ in GROUPS:
        for seed in SEEDS:
            path=root/'outputs/validation/pool_baseline'/folder/str(seed)/'candidates.jsonl'
            records=read_jsonl(path)
            assert len(records)==961
            initials.append(records[0]['objective'])
            sources.append(dict(path=path.relative_to(root).as_posix(),sha256=digest(path)))
            for generation in range(1,81):
                batch=[r['objective'] for r in records if r['generation']==generation]
                assert len(batch)==12
                rows.append(dict(group=group,seed=seed,generation=generation,candidate_count=12,population_mean=float(np.mean(batch))))
    assert len(set(initials))==1
    data=pd.DataFrame(rows)
    summary=data.groupby(['group','generation']).population_mean.agg(['mean','std','count']).reset_index()
    assert len(data)==480 and len(summary)==160 and (summary['count']==3).all()
    source=root/'outputs/chapters/chapter4/figures/search_population_mean_sd.csv'
    expected=pd.read_csv(source)
    pd.testing.assert_frame_equal(summary,expected,check_exact=False,atol=1e-14,rtol=1e-12)
    data.to_csv(output/'search_population_seed_means.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(output/'search_population_mean_sd.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun','Arial'],
        'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8.5,'legend.frameon':False,'axes.linewidth':.65,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none',
        'pdf.fonttype':42,'axes.unicode_minus':False,'path.simplify':False})
    fig,ax=plt.subplots(figsize=(160/25.4,80/25.4))
    fig.subplots_adjust(left=.12,right=.98,bottom=.17,top=.97)
    for (group,_,label),color,style in zip(GROUPS,['#285f8c','#7f8b98'],['-',(0,(5,2))]):
        s=summary[summary.group==group]
        x,y,sd=(s[k].to_numpy() for k in ['generation','mean','std'])
        assert np.array_equal(x,np.arange(1,81))
        ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12,linewidth=0)
        ax.plot(x,y,color=color,ls=style,lw=1.35,label=label)
    ax.axhline(initials[0],color='#8a8a8a',ls=':',lw=.8,label='初值目标值')
    ax.set(xlim=(1,80),ylim=(.400,.442),xticks=[1,20,40,60,80],
           yticks=[.400,.410,.420,.430,.440],xlabel='迭代代数',ylabel='每代候选平均训练目标')
    ax.tick_params(width=.65,length=3)
    ax.hlines([.410,.420,.430],1,80,color='#ededed',lw=.45,zorder=0)
    ax.legend(loc='upper right',handlelength=2.6,borderaxespad=.6,labelspacing=.45)
    fig.canvas.draw()
    write_json(output/'alignment.json',dict(status='not applicable',axes=1,
        bounds=list(ax.get_window_extent().bounds),reason='Single plot area'))
    for ext in ['svg','pdf']:
        fig.savefig(output/('search.'+ext),bbox_inches='tight',pad_inches=.04)
    fig.savefig(output/'search.png',dpi=600,bbox_inches='tight',pad_inches=.04)
    fig.savefig(output/'preview.png',dpi=150,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
    write_json(output/'provenance.json',dict(sources=sources,candidates=5760,
        center='mean of three seed-wise means of twelve candidates',
        spread='sample standard deviation across three seeds, ddof=1',
        smoothing=False,exclusions='Initial configuration shown separately as reference',
        source_data_reproduced=True,reuse_level='Exact archived style, portable data paths'))
