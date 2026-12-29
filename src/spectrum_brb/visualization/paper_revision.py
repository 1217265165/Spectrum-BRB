# -*- coding: utf-8 -*-
"""Paper-size replacements for two figures, using archived observations only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from spectrum_brb.io import read_jsonl, digest, write_json
from spectrum_brb.visualization.chapters import export
from spectrum_brb.visualization.training import GROUPS, SEEDS
from spectrum_brb.optimization.pool_parameters import comparison_key


def training_series(root):
    """Rebuild both statistics and verify history against the comparison rule."""
    rows, sources, initials = [], [], []
    for group, folder, _ in GROUPS:
        for seed in SEEDS:
            source = root/'results/archived_runs'/folder/str(seed)/'candidates.jsonl'
            candidates = read_jsonl(source)
            assert len(candidates) == 961
            assert [r['evaluation'] for r in candidates] == list(range(961))
            sources.append(source)
            initial = candidates[0]
            initials.append(initial['objective'])
            best = initial
            for generation in range(1, 81):
                batch = candidates[(generation-1)*12+1:generation*12+1]
                assert len(batch) == 12 and all(r['generation'] == generation for r in batch)
                for candidate in batch:
                    best = min((best, candidate), key=comparison_key)
                    assert candidate['selected_evaluation'] == best['evaluation']
                    assert abs(candidate['selected_objective']-best['objective']) < 1e-14
                rows.append(dict(group=group, seed=seed, generation=generation,
                    candidate_count=12, population_mean=np.mean([r['objective'] for r in batch]),
                    selected_objective=best['objective'], selected_evaluation=best['evaluation']))
    assert len(set(initials)) == 1
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['group', 'generation']).agg(
        population_mean=('population_mean', 'mean'), population_sd=('population_mean', 'std'),
        selected_mean=('selected_objective', 'mean'), selected_sd=('selected_objective', 'std')).reset_index()
    archived = pd.read_csv(root/'results/chapter4/figures/search_population_mean_sd.csv')
    np.testing.assert_allclose(summary.population_mean, archived['mean'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(summary.population_sd, archived['std'], atol=1e-14, rtol=0)
    return frame, summary, initials[0], sources


def response_series(root):
    source = root/'results/chapter2/data/figure_response_source_data.csv'
    frame = pd.read_csv(source)
    assert len(frame) == 820 and np.all(np.diff(frame.frequency_hz) > 0)
    ids = ['SA16_%02d' % i for i in range(1, 17)]
    residual = frame.loc[2:817, ids].sub(frame.rrs_dbm.loc[2:817], axis=0)
    residual.insert(0, 'frequency_ghz', frame.frequency_hz.loc[2:817]/1e9)
    assert residual.shape == (816, 17) and np.isfinite(residual.to_numpy()).all()
    return residual, source


def render_responses(root, out):
    data, source = response_series(root)
    names_path = root/'results/chapter3/tables/module_name_index.csv'
    names = pd.read_csv(names_path).set_index('module_id').module_name.to_dict()
    display = dict(names)
    display.update(SA16_02='低频段前置\n低通滤波器', SA16_03='低频段\n第一混频器',
                   SA16_05='时钟合成与\n同步网络', SA16_06='本振源\n（谐波发生器）')
    limits = [(-.12,.02),(-.18,.02),(-.12,.02),(-.05,.03),
              (-.01,.01),(-.05,.03),(-.12,.02),(-.12,.02),
              (-.01,.05),(-.02,.12),(-.12,.02),(-.01,.01),
              (-.05,.01),(-.12,.02),(-.12,.02),(-.02,.02)]
    ticks = [[-.10,0],[-.15,0],[-.10,0],[-.04,0,.02],
             [-.01,0,.01],[-.04,0,.02],[-.10,0],[-.10,0],
             [0,.04],[0,.10],[-.10,0],[-.01,0,.01],
             [-.04,0],[-.10,0],[-.10,0],[-.02,0,.02]]
    fig, axes = plt.subplots(4, 4, figsize=(160/25.4, 130/25.4))
    fig.subplots_adjust(left=.11, right=.985, bottom=.09, top=.90, wspace=.57, hspace=1.02)
    for index, (ax, mid) in enumerate(zip(axes.flat, names)):
        y = data[mid].to_numpy()
        low, high = limits[index]
        assert y.min() > low and y.max() < high
        ax.axhline(0, color='#a6a6a6', ls=(0,(2,2)), lw=.55, zorder=0)
        ax.plot(data.frequency_ghz, y, color='#34678c', lw=.68)
        ax.set(xlim=(0,8.2), ylim=(low,high), xticks=[0,4,8], yticks=ticks[index])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: '0' if v == 0 else f'{v:.2f}'))
        ax.tick_params(length=2.5, width=.55, pad=2, labelsize=7.8)
        title = f'{index+1:02d}  {display[mid]}'
        ax.text(0, 1.12, title, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=8.2, linespacing=1.4)
    fig.supylabel('残差 / dB', x=.008, fontsize=9)
    fig.supxlabel('频率 / GHz', y=.013, fontsize=9)
    data.to_csv(out/'figure2_11_data.csv', index=False, encoding='utf-8-sig')
    export(fig, list(axes.flat), out, 'figure2_11', [source, names_path])
    return dict(raw_points_per_module=820, displayed_points_per_module=816, modules=16,
        selection='Existing representative traces; exclude first/last two points exactly as archived',
        transformation='response_dbm minus rrs_dbm; no offset, normalization or smoothing',
        axes='Common frequency axis; explicitly labelled individual residual scales; zero included',
        claim='Representative shapes, not classification accuracy or independent repeated experiments')


def render_training(root, out):
    data, summary, initial, sources = training_series(root)
    fig, axes = plt.subplots(1, 2, figsize=(160/25.4, 70/25.4))
    fig.subplots_adjust(left=.10, right=.985, bottom=.25, top=.84, wspace=.24)
    colors = ['#285f8c', '#686c73']
    styles = ['-', (0,(4,2))]
    handles = []
    for (group, _, label), color, style in zip(GROUPS, colors, styles):
        values = summary[summary.group == group]
        x = values.generation.to_numpy()
        assert np.array_equal(x, np.arange(1,81))
        for ax, key in zip(axes, ['population_mean', 'selected_mean']):
            line, = ax.plot(x, values[key], color=color, ls=style, lw=1.3, label=label,
                           drawstyle='default' if key == 'population_mean' else 'steps-post')
            if ax is axes[0]: handles.append(line)
    for i, ax in enumerate(axes):
        ref = ax.axhline(initial, color='#888888', ls=(0,(1,2)), lw=.65, label='初值目标值')
        ax.set(xlim=(1,80), ylim=(.402,.436), xticks=[1,20,40,60,80],
               yticks=[.405,.415,.425,.435])
        ax.tick_params(width=.6, length=3, pad=3)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:.3f}'))
        ax.set_xlabel('迭代代数', labelpad=4)
        ax.text(.5,-.29,['(a) 每代采样候选','(b) 历史选定配置'][i],
                transform=ax.transAxes,ha='center',va='top',fontsize=9)
    axes[0].set_ylabel('训练联合目标（越小越好）', labelpad=5)
    fig.legend(handles+[ref], [g[2] for g in GROUPS]+['初值目标值'], loc='upper center',
               bbox_to_anchor=(.53,1.0), ncol=3, handlelength=2.6, columnspacing=1.5, fontsize=8.5)
    data.to_csv(out/'figure4_6_seed_data.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(out/'figure4_6_summary.csv', index=False, encoding='utf-8-sig')
    export(fig, list(axes), out, 'figure4_6', sources)
    return dict(new_candidates=5760, seeds=SEEDS, generations=80, population=12,
        initial_objective=initial, history='Archived feasibility-first selection, NOT unfiltered minimum',
        lines='Mean across all three seed-wise values',
        dispersion='Individual seeds and SD exported as CSV; omitted from both main panels for clarity; no stability claim',
        left_panel='Mean objective of all 12 new sampled candidates; generation 0 not inserted',
        right_panel='End-of-generation selected configuration; comparison rule checked candidate by candidate',
        smoothing=False, interpolation=False,
        claim='Training search and retention only; not evidence of development accuracy gain')


def render(root, out, figure='all'):
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun','DejaVu Sans'],
        'font.size':9, 'axes.labelsize':9, 'xtick.labelsize':8, 'ytick.labelsize':8,
        'legend.frameon':False, 'axes.linewidth':.6, 'axes.spines.top':False,
        'axes.spines.right':False, 'svg.fonttype':'none', 'pdf.fonttype':42,
        'axes.unicode_minus':False, 'path.simplify':False})
    contract = dict(backend='Python matplotlib', width_mm=160, dpi=600,
                    font='SimSun Chinese; Times New Roman Latin and numerals',
                    source_code_sha256=digest(Path(__file__)), new_experiments=False)
    if figure in ('all','2-11'): contract['figure2_11'] = render_responses(root,out)
    if figure in ('all','4-6'): contract['figure4_6'] = render_training(root,out)
    write_json(out/'figure_contract.json', contract)
