# -*- coding: utf-8 -*-
"""Plot generation population objectives from the six archived training runs."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.redraw_sa16_selected_search import SOURCE, GROUPS, SEEDS, digest, read_rows
from tools.build_sa16_pool_acceptance_chapter import picture, render
from audit_panel_alignment import require_matplotlib_panel_alignment


def main(out):
    qa, figures = out/'qa', out/'figures'
    audit_path = qa/'population_progress_audit.json'
    if audit_path.exists():
        backup = Path(json.loads(audit_path.read_text(encoding='utf-8'))['backup'])
    else:
        backup = out.with_name(out.name+'_before_population_mean_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
        shutil.copytree(out, backup)
    for ext in ['svg', 'png', 'pdf']:
        shutil.copy2(backup/'figures'/('search.'+ext), figures/('search_selected_steps.'+ext))
    rows, sources, initials = [], [], []
    for group, folder, _ in GROUPS:
        for seed in SEEDS:
            path = SOURCE/folder/str(seed)/'candidates.jsonl'
            records = read_rows(path)
            assert len(records) == 961
            initials.append(records[0]['objective'])
            for g in range(1, 81):
                batch = [r for r in records if r['generation'] == g]
                assert len(batch) == 12
                values = np.array([r['objective'] for r in batch])
                rows.append(dict(group=group, seed=seed, generation=g,
                                 candidate_count=12, population_mean=float(values.mean())))
            sources.append(dict(path=str(path), sha256=digest(path)))
    assert len(set(initials)) == 1
    data = pd.DataFrame(rows)
    summary = data.groupby(['group', 'generation']).population_mean.agg(['mean', 'std', 'count']).reset_index()
    assert len(data) == 480 and len(summary) == 160 and (summary['count'] == 3).all()
    data.to_csv(figures/'search_population_seed_means.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(figures/'search_population_mean_sd.csv', index=False, encoding='utf-8-sig')

    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun', 'Arial'],
                         'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8.5,
                         'legend.frameon': False, 'axes.linewidth': .65,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.unicode_minus': False, 'path.simplify': False})
    fig, ax = plt.subplots(figsize=(160/25.4, 80/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.17, top=.97)
    for (group, _, label), color, style in zip(GROUPS, ['#285f8c', '#7f8b98'], ['-', (0, (5, 2))]):
        s = summary[summary.group == group]
        x, y, sd = (s[k].to_numpy() for k in ['generation', 'mean', 'std'])
        assert len(x) == 80 and np.array_equal(x, np.arange(1, 81))
        ax.fill_between(x, y-sd, y+sd, color=color, alpha=.12, linewidth=0)
        ax.plot(x, y, color=color, ls=style, lw=1.35, label=label)
    ax.axhline(initials[0], color='#8a8a8a', ls=':', lw=.8, label='初值目标值')
    ax.set(xlim=(1, 80), ylim=(.400, .442), xticks=[1, 20, 40, 60, 80],
           yticks=[.400, .410, .420, .430, .440], xlabel='迭代代数',
           ylabel='每代候选平均训练目标')
    ax.tick_params(width=.65, length=3)
    ax.hlines([.410, .420, .430], 1, 80, color='#ededed', lw=.45, zorder=0)
    ax.legend(loc='upper right', handlelength=2.6, borderaxespad=.6, labelspacing=.45)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(qa/'population_progress.alignment.json'), strict=True)
    fig.savefig(figures/'search.svg', bbox_inches='tight', pad_inches=.04)
    fig.savefig(figures/'search.pdf', bbox_inches='tight', pad_inches=.04)
    fig.savefig(figures/'search.png', dpi=600, bbox_inches='tight', pad_inches=.04)
    fig.savefig(figures/'search_preview.png', dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

    original = (backup/'chapter4_revised.md').read_text(encoding='utf-8')
    start = original.index('![图4-6')
    stop = original.index('聚合学习所选运行的投影触发率', start)
    block = picture('search', '图4-6 两种参数化的逐代候选平均训练目标',
                    'Figure 4-6 Generation-wise mean candidate objectives for two parameterizations',
                    '曲线为每代候选目标的跨种子均值（每种子12个候选），阴影为±1个样本标准差（n=3，非置信区间）。'
                    '共80代、5760次新候选评价，含不可行候选；未平滑或补点。点线为初值，目标越小越好。')
    block += ('图4-6反映搜索种群的逐代变化。两种参数化的候选平均目标在前期总体下降，后期仍存在采样波动，'
              '仅聚合学习的后期平均目标高于联合学习。阴影描述三个预定种子间的运行差异，'
              '不表示当代全部候选的取值范围。该图不施加累计最小值处理，因此保留候选目标的实际回升；'
              '历史选定配置的阶梯轨迹及全部候选分布见附录。\n\n'
              '按冻结训练规则选中的仅聚合与联合学习目标分别约为0.40899和0.40507，初值为0.42933。'
              '候选种群的平均目标不替代最终配置的选择依据。联合学习的训练目标更低，'
              '但表4-1中的开发Top-1和Top-3均低于仅聚合方案，故不能将搜索目标的下降直接解释为开发定位改善。'
              '同起点同步与交替延续见附录，该补充对照未产生超出原聚合配置的新定位收益。\n\n')
    revised = original[:start]+block+original[stop:]
    render(out, revised, 'chapter4_revised', '第四章 基于投影约束的分层BRB可信优化方法')
    appendix = (backup/'appendix.md').read_text(encoding='utf-8')
    appendix += '\n\n## 逐种子历史选定配置\n\n以下保留每个种子的全部80代选定记录，第0代为归档初值。水平区段表示未接受更优目标配置，不表示停止采样。\n'
    appendix += picture('search_selected_steps', '附图 各种子的历史选定目标', 'Retained objectives of individual seeds')
    appendix += '\n[逐种子每代12候选均值](figures/search_population_seed_means.csv) · [跨种子均值与样本标准差](figures/search_population_mean_sd.csv)\n'
    render(out, appendix, 'appendix', '第四章附录')
    changes = (backup/'changes.md').read_text(encoding='utf-8')
    changes += '\n\n## 图4-6逐代种群展示\n\n主图改为每代候选平均目标及跨种子样本标准差，完整使用六次运行的5760个新候选。历史选定阶梯图移入附录。统计量名称、图注与相关正文同步调整，未修改实验、选参、表格或其他图件。\n'
    render(out, changes, 'changes', '第四章修改说明')
    assert [s for s in original.splitlines() if s.startswith('|')] == [s for s in revised.splitlines() if s.startswith('|')]
    assert all(digest(p) == digest(figures/p.name) for p in (backup/'figures').glob('*.svg') if p.name != 'search.svg')
    assert all(digest(Path(s['path'])) == s['sha256'] for s in sources)
    audit = dict(backup=str(backup), source_hashes=sources, candidates=5760, generations=80,
                 runs_per_group=3, candidates_per_generation_per_seed=12,
                 main_statistic='Mean across three seed-wise population means',
                 spread='Sample standard deviation across three seed-wise population means (ddof=1)',
                 source_rows=480, plotted_rows=160, smoothing=False, new_experiments=False,
                 tables_and_other_figures_unchanged=True,
                 contract={'question': 'How does the average sampled objective evolve with generation?',
                           'archetype': 'quantitative grid', 'width_mm': 160,
                           'historical_selection': 'Separate appendix, not represented by the main curves'})
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    shutil.copy2(__file__, out/Path(__file__).name)
    print(json.dumps({'updated': str(out), 'backup': str(backup)}, ensure_ascii=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
