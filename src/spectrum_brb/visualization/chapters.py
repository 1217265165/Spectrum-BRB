"""Independent figure exports from frozen chapter source data, without fitting."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from spectrum_brb.inference.taxonomy import ROUTES
from spectrum_brb.io import write_json, digest

METHODS=['HBRB','HCF','BRB-P','BRB-MU','DBRB','A-IBRB']
BLUE='#47749d'; LIGHT='#aec0cf'; GRAY='#777777'


def export(fig, axes, out, name, sources):
    fig.canvas.draw()
    rectangles=[dict(x=ax.get_position().x0*fig.get_figwidth()*72,
                     y=ax.get_position().y0*fig.get_figheight()*72,
                     w=ax.get_position().width*fig.get_figwidth()*72,
                     h=ax.get_position().height*fig.get_figheight()*72) for ax in axes]
    if len(axes)>1:
        assert np.ptp([r['w'] for r in rectangles])<1.5
        assert np.ptp([r['h'] for r in rectangles])<1.5
    write_json(out/(name+'.alignment.json'),dict(rectangles_pt=rectangles,tolerance_pt=1.5,
        status='passed' if len(axes)>1 else 'not applicable; single panel'))
    helper=Path.home()/'.codex/skills/nature-figure/scripts/audit_panel_alignment.py'
    if helper.exists():
        spec=importlib.util.spec_from_file_location('figure_alignment',helper)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod.require_matplotlib_panel_alignment(fig,axes=axes,json_out=str(out/(name+'.alignment.json')),strict=True)
    for ext in ['svg','pdf']:
        fig.savefig(out/(name+'.'+ext),facecolor='white',bbox_inches='tight',pad_inches=.03)
    fig.savefig(out/(name+'.png'),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.03)
    fig.savefig(out/(name+'_preview.png'),dpi=150,facecolor='white',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
    write_json(out/(name+'.source.json'),dict(sources=[dict(file=p.name,sha256=digest(p)) for p in sources],
        selection='All rows in the stated training or development scope',smoothing=False,
        claim='Descriptive archived comparison; not a new experiment',backend='Python matplotlib'))


def render_chapter(root,out,chapter,figure='all',baseline=None):
    allowed2=['quality','responses','healthy']
    allowed3=['system-accuracy','system-macro-f1','system-cm','module-cm','module-performance','routing','efficiency']
    allowed=allowed2 if chapter=='chapter2' else allowed3
    if figure!='all' and figure not in allowed:raise ValueError('Choose '+', '.join(allowed))
    selected=allowed if figure=='all' else [figure]
    if chapter=='chapter2' and 'healthy' in selected and baseline is None:
        raise ValueError('The healthy plot requires --baseline pointing to the private healthy baseline; quality/responses do not')
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun','DejaVu Sans'],'font.size':9,
                         'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
                         'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    if chapter=='chapter2':
        data=root/'outputs/simulation/reference'
        if 'quality' in selected:
            source=data/'training_quality_metrics.csv';df=pd.read_csv(source)
            fig,axes=plt.subplots(2,2,figsize=(6.3,5.2));fig.subplots_adjust(left=.12,right=.98,bottom=.10,top=.96,wspace=.44,hspace=.46)
            states=['normal','amp_error','freq_error','ref_error']
            specs=[('abs_residual_p95_db','P95 absolute residual (dB)'),('hf_noise_std_db','High-frequency residual (dB)'),
                   ('roughness_std_db','Roughness (dB)'),('outside_envelope_fraction','Outside-envelope fraction')]
            for i,(ax,(key,label)) in enumerate(zip(axes.flat,specs)):
                arrays=[df.loc[df.system_state==s,key] for s in states]
                bp=ax.boxplot(arrays,labels=['Norm.','Amp.','Freq.','Ref.'],widths=.5,patch_artist=True,
                    medianprops=dict(color='#333333',linewidth=.9),flierprops=dict(marker='o',markersize=2,markerfacecolor='none',markeredgewidth=.4))
                for patch,color in zip(bp['boxes'],['#dddddd','#c2d2df','#c2d9cd','#d8c8cd']):patch.set_facecolor(color)
                ax.set_ylabel(label);ax.set_title('('+chr(97+i)+')',loc='left',pad=5);ax.grid(axis='y',ls=':',color='.9',lw=.5);ax.set_axisbelow(True)
            export(fig,list(axes.flat),out,'quality',[source])
        if 'responses' in selected:
            source=data/'figure_response_source_data.csv';df=pd.read_csv(source);f=df.frequency_hz.to_numpy()/1e9
            fig,axes=plt.subplots(3,1,figsize=(6.3,6.0));fig.subplots_adjust(left=.12,right=.98,bottom=.09,top=.96,hspace=.67)
            colors=['#47749d','#658c72','#9b6e68','#777777','#8675a0','#ae8b55','#508b92','#a0778b','#485c69']
            for i,(ax,(state,ids)) in enumerate(zip(axes,ROUTES.items())):
                for j,mid in enumerate(ids):ax.plot(f[2:-2],(df[mid]-df.rrs_dbm).to_numpy()[2:-2],lw=1,color=colors[j],ls=['-','--',':'][j//3],label=mid[-2:])
                ax.set_ylabel('Residual (dB)');ax.set_xlabel('Frequency (GHz)');ax.set_xlim(f[2],f[-3])
                ax.set_title(f'({chr(97+i)}) '+state,loc='left',pad=16)
                ax.legend(ncol=len(ids),loc='lower right',bbox_to_anchor=(1,1.01),handlelength=1.2,columnspacing=.7)
                ax.grid(axis='y',ls=':',color='.9',lw=.5)
            export(fig,list(axes),out,'responses',[source])
        if 'healthy' in selected:
            source=data/'figure_response_source_data.csv';df=pd.read_csv(source)
            with np.load(baseline,allow_pickle=False) as z: b={k:z[k] for k in ['frequency','rrs','lower','upper','traces']}
            assert len(b['traces'])==64
            fig,axes=plt.subplots(1,2,figsize=(6.3,2.7));fig.subplots_adjust(left=.10,right=.98,bottom=.22,top=.83,wspace=.33)
            f=b['frequency']/1e9
            for y in b['traces']:axes[0].plot(f,y,color='.75',lw=.4,alpha=.5)
            axes[0].fill_between(f,b['lower'],b['upper'],color=LIGHT,alpha=.4,label='Healthy envelope')
            axes[0].plot(f,b['rrs'],color='black',lw=1,label='RRS')
            axes[0].plot(df.frequency_hz/1e9,df.normal,color=BLUE,lw=.9,label='Simulated normal')
            axes[1].plot(f,b['rrs'],color='black',lw=1,label='RRS')
            for s,c in zip(['amp_error','freq_error','ref_error'],[BLUE,'#658c72','#9b6e68']):axes[1].plot(df.frequency_hz/1e9,df[s],label=s,color=c,lw=.9)
            for i,ax in enumerate(axes):
                ax.set_xlabel('Frequency (GHz)\n'+['(a) Healthy reference','(b) Simulated responses'][i])
                ax.set_ylabel('Amplitude (dBm)')
                ax.legend(fontsize=7,loc='lower left',bbox_to_anchor=(0,1.02),ncol=2)
            export(fig,list(axes),out,'healthy',[source,baseline])
    else:
        folder=root/'outputs/chapters/chapter3';source=folder/'tables/comprehensive_final.csv'
        d=pd.read_csv(source).set_index('method').loc[METHODS]
        for key,column,title in [('system-accuracy','Accuracy','System accuracy (%)'),('system-macro-f1','Macro_F1','Macro-F1 (%)')]:
            if key not in selected:continue
            fig,ax=plt.subplots(figsize=(6.3,3.2));fig.subplots_adjust(left=.12,right=.98,bottom=.20,top=.95)
            y=100*d[column].to_numpy();ax.bar(METHODS,y,color=BLUE,width=.55)
            for x,v in enumerate(y):ax.text(x,v+1.4,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
            ax.set_ylim(0,105);ax.set_ylabel(title);ax.set_axisbelow(True)
            export(fig,[ax],out,key,[source])
        if 'module-performance' in selected:
            fig,ax=plt.subplots(figsize=(6.3,3.2));fig.subplots_adjust(left=.12,right=.98,bottom=.20,top=.95)
            x=np.arange(6)
            for shift,col,label,c in [(-.17,'Top1','Top-1',LIGHT),(.17,'Top3','Top-3',BLUE)]:
                y=100*d[col].to_numpy();ax.bar(x+shift,y,width=.29,color=c,label=label)
                for xx,v in zip(x+shift,y):ax.text(xx,v+1.2,f'{v:.2f}',ha='center',fontsize=8)
            ax.set_xticks(x,METHODS);ax.set_ylim(0,105);ax.set_ylabel('Module accuracy (%)');ax.legend(ncol=2,loc='upper right')
            ax.set_axisbelow(True);export(fig,[ax],out,'module-performance',[source])
        cm_names=['system_cm_'+m for m in METHODS] if 'system-cm' in selected else []
        if 'module-cm' in selected:cm_names+=['module_cm_HBRB']
        for name in cm_names:
            path=folder/'tables'/(name+'.csv');cm=pd.read_csv(path,index_col=0)
            if 'NO_OUTPUT' in cm:cm=cm.drop(columns='NO_OUTPUT')
            fig,ax=plt.subplots(figsize=(6.3,5.5) if name.startswith('module') else (4.2,3.7))
            fig.subplots_adjust(left=.17,right=.83,bottom=.16,top=.97)
            v=cm.to_numpy();im=ax.imshow(v,cmap='Blues',vmin=0,vmax=15 if len(v)==16 else 135)
            labels=[str(c)[-2:] for c in cm.columns] if len(v)==16 else ['N','A','F','R']
            ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels)
            ax.set_xlabel('Predicted');ax.set_ylabel('True')
            for i in range(len(v)):
                for j in range(v.shape[1]):ax.text(j,i,str(int(v[i,j])),ha='center',va='center',fontsize=8,color='white' if v[i,j]>im.get_clim()[1]*.5 else 'black')
            ca=fig.add_axes([.86,.22,.025,.55]);fig.colorbar(im,cax=ca)
            export(fig,[ax],out,name,[path])
        if 'efficiency' in selected:
            fig,ax=plt.subplots(figsize=(6.3,3.2));fig.subplots_adjust(left=.13,right=.98,bottom=.20,top=.95)
            y=d.inference_ms_median
            ax.errorbar(METHODS,y,yerr=[y-d.inference_ms_p25,d.inference_ms_p75-y],fmt='o',color=BLUE,capsize=4)
            ax.set_ylim(bottom=0);ax.set_ylabel('Inference time (ms/sample)')
            export(fig,[ax],out,'efficiency',[source])
        if 'routing' in selected:
            path=folder/'tables/route_metrics.csv';v=pd.read_csv(path).set_index('method').loc[['AllCalibrated','HardCalibrated','CalibratedNoLift']]
            fig,ax=plt.subplots(figsize=(6.3,3.2));fig.subplots_adjust(left=.13,right=.98,bottom=.20,top=.95)
            x=np.arange(3)
            for shift,col,c in [(-.17,'Top1',LIGHT),(.17,'Top3',BLUE)]:
                y=100*v[col].to_numpy();ax.bar(x+shift,y,width=.30,label=col.replace('Top','Top-'),color=c)
                for xx,val in zip(x+shift,y):ax.text(xx,val+1.4,f'{val:.2f}',ha='center',fontsize=9)
            ax.set_xticks(x,['All candidates','Hard routing','Soft gating']);ax.set_ylabel('Module accuracy (%)');ax.set_ylim(0,105)
            ax.legend(loc='upper left',ncol=2);ax.set_axisbelow(True)
            export(fig,[ax],out,'routing',[path])
