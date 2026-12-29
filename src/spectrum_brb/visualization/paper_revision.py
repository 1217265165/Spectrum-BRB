# -*- coding: utf-8 -*-
"""Paper-size replacements using archived observations and frozen selections."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from spectrum_brb.io import read_json, read_jsonl, digest, write_json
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


def localization_series(root):
    """Verify frozen seed selection, then recount archived rankings, without inference."""
    source = root/'results/chapter4/figures/performance_data.csv'
    archived = pd.read_csv(source)
    groups = [('Baseline', '固定参数模型'), ('PoolOnly', '聚合参数优化'),
              ('PoolSensitivity', '聚合与灵敏度联合优化')]
    assert archived.group.tolist() == [g for g, _ in groups]
    sources, rows, identities = [source], [], None
    for group, label in groups:
        expected = archived[archived.group == group].iloc[0]
        seed = int(expected.seed)
        if group != 'Baseline':
            folder = 'controls' if group == 'PoolOnly' else 'runs'
            paths = [root/'results/archived_runs'/folder/str(s)/'selected.json' for s in SEEDS]
            selections = [read_json(p) for p in paths]
            selected = min(selections, key=lambda r: (r['objective'], r['seed']))
            assert selected['seed'] == seed, 'Archived choice differs from training-only selection'
            sources.extend(paths)
        path = root/'results/archived_runs/predictions'/f'development_{group}_{seed}_predictions.jsonl'
        records = read_jsonl(path)
        pairs = {r['sample_id']: r['truth'] for r in records}
        assert len(records) == len(pairs) == 240
        assert all(sum(t == f'SA16_{m:02d}' for t in pairs.values()) == 15 for m in range(1, 17))
        if identities is None:
            identities = pairs
        assert pairs == identities, 'Comparison samples or labels changed'
        hits = [sum(r['truth'] in r['ranking'][:k] for r in records) for k in (1, 3)]
        for record in records:
            assert len(record['ranking']) == len(set(record['ranking']))
            for k in (1, 3):
                assert bool(record[f'Top{k}']) == (record['truth'] in record['ranking'][:k])
        mrr = np.mean([1/(r['ranking'].index(r['truth'])+1) if r['truth'] in r['ranking'] else 0
                       for r in records])
        assert hits == [int(expected.Top1_hits), int(expected.Top3_hits)]
        np.testing.assert_allclose([h/240*100 for h in hits],
                                   [expected.Top1_percent, expected.Top3_percent], atol=1e-12, rtol=0)
        np.testing.assert_allclose(mrr, expected.MRR, atol=1e-14, rtol=0)
        rows.append(dict(group=group, method=label, seed=seed, n=240, Top1_hits=hits[0], Top3_hits=hits[1],
                         Top1_percent=hits[0]/240*100, Top3_percent=hits[1]/240*100, MRR=mrr))
        sources.append(path)
    return pd.DataFrame(rows), sources


def render_localization(root, out):
    data, sources = localization_series(root)
    style_sources = [root/'results/chapter3/figures'/f'{name}.svg'
                     for name in ('system_accuracy', 'system_macro_f1')]
    colors = ['#7594be', '#dc936d']
    for path, color in zip(style_sources, colors):
        assert f'fill: {color}' in path.read_text(encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(160/25.4, 55/25.4))
    fig.subplots_adjust(left=.085, right=.985, bottom=.28, top=.97, wspace=.31)
    labels = ['固定参数\n模型', '聚合参数\n优化', '聚合与灵敏度\n联合优化']
    for i, (ax, key, color) in enumerate(zip(axes, ['Top1_percent', 'Top3_percent'], colors)):
        values = data[key].to_numpy()
        ax.bar(np.arange(3), values, width=.48, color=color, edgecolor='none', zorder=3)
        for x, value in enumerate(values):
            ax.annotate(f'{value:.2f}%', (x, value), xytext=(0, 4), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9.2, fontweight='bold')
        ax.set(xlim=(-.55, 2.55), ylim=(0, 105), yticks=np.arange(0, 101, 20), xticks=np.arange(3))
        ax.set_xticklabels(labels, fontsize=8.2, linespacing=1.15)
        ax.set_ylabel(f'Top-{1 if i == 0 else 3} (%)', fontsize=9.5, fontweight='bold', labelpad=4)
        ax.tick_params(axis='both', length=3, width=.65, pad=3)
        ax.grid(axis='y', color='#d4dae2', linewidth=.5, linestyle=(0, (1.5, 1)))
        ax.set_axisbelow(True)
        ax.text(.5, -.31, ['(a) 首位定位准确率', '(b) 前三候选覆盖率'][i],
                transform=ax.transAxes, ha='center', va='top', fontsize=9)
    data.to_csv(out/'figure4_7_data.csv', index=False, encoding='utf-8-sig')
    export(fig, list(axes), out, 'figure4_7', sources+style_sources)
    return dict(archetype='quantitative grid', n=240, same_samples=True,
        selection='Frozen training-selected configurations, not selected by development accuracy',
        statistic='Top-k hit percentage recounted from all archived rankings; no new inference',
        left_panel='Top-1: first diagnosis', right_panel='Top-3: candidate coverage',
        axes='Both start at zero with identical 0-105 limits; no inset or broken scale',
        style='Chapter 3 Figure 3-8 blue/orange, SimSun and Times New Roman, light horizontal grid',
        uncertainty='Single fixed development set per frozen configuration; no unsupported error bars',
        claim='Pooling improves Top-3 by 2.50 percentage points with Top-1 lower by 0.42 points; joint learning does not improve both')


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
    if figure in ('all','4-7'): contract['figure4_7'] = render_localization(root,out)
    write_json(out/'figure_contract.json', contract)
