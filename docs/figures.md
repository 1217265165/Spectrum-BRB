# 独立绘图索引

安装见[复现说明](reproducibility.md)。所有绘图命令只读取指定来源，不启动寻优。

| 章节 | 图件 | 入口 |
|---|---|---|
| 第二章 | 健康曲线、RRS、包络 | `chapter2 --action plot --figure healthy --baseline ...` |
| 第二章 | 质量指标四面板 | `chapter2 --action plot --figure quality` |
| 第二章 | 16模块代表性残差 | `chapter2 --action plot --figure responses` |
| 第三章 | 系统准确率、Macro-F1 | `chapter3 --action plot --figure system-accuracy` / `system-macro-f1` |
| 第三章 | 六方法系统混淆矩阵 | `chapter3 --action plot --figure system-cm` |
| 第三章 | 模块混淆矩阵、Top-K | `chapter3 --action plot --figure module-cm` / `module-performance` |
| 第三章 | 同温度门控比较、耗时 | `chapter3 --action plot --figure routing` / `efficiency` |
| 第四章 | 全部真实候选逐代平均目标 | `plot` |
| 第二章新版 | 图2-11，统一残差图与幅度/形状分解 | `paper-figures --figure 2-11` |
| 第四章新版 | 图4-6，采样与历史选定配置 | `paper-figures --figure 4-6` |
| 第四章新版 | 图4-7，第三章原图风格的Top-1/Top-3双面板 | `paper-figures --figure 4-7` |

以上命令均以 `spectrum-brb` 开头，省略 `--output`时自动写入对应章节的 `runs/<时间>/`，不覆盖原图。第四章其余冻结图及源数据见 `outputs/chapters/chapter4/` 和[第四章原稿快照](../outputs/chapters/chapter4/chapter4_revised.md)。流程示意图不属于实验绘图命令。

输出SVG、PDF、600 dpi PNG，不插值补造曲线、不平滑替换原记录。`.source.json` 说明来源；同组面板尺寸检查在 `.alignment.json`。仅健康图依赖私有实测基准。

新图和旧稿图分目录保存。论文改用同温度门控表时，应使用 `routing` 新图，而不是旧未校准对照。

## 2026-12-29论文图修订

运行 `spectrum-brb paper-figures` 可同时生成三张新版图，写入 `outputs/chapters/combined_runs/`；用上表的 `--figure` 独立绘制时写入对应章节。[图2-11与图4-6](../outputs/archive/figures/revision_20261229/README.md)、[图4-7](../outputs/archive/figures/figure4_7_20261229/README.md)另存，旧图不覆盖。

- 图2-11最新版沿用16条原代表曲线，每条保留816个频点。统一残差色标展示全部模块，右侧分别给出均值偏移和去均值形状RMS，RMS使用明确标注的对数坐标；不平滑、不逐模块归一化。旧4×4草图保留为历史版本。[新版与源数据](../outputs/chapters/chapter2/figure2_11/README.md)。
- 图4-6左侧为各代12候选的平均目标再跨三种子平均；右侧为每代结束时按冻结规则保留配置的目标再跨三种子平均。不是任意候选的最小值，也不是跨种子最终选中的那一条曲线。
- 主图不叠加离散度阴影，三种子完整曲线与标准差均在CSV中保留。每条曲线80代，无平滑、插值、补点；初值为单独参考线。
- 按约156毫米论文插图宽度检查；中文宋体，英文及数字Times New Roman。SVG/PDF保留文字，PNG为600 dpi。
- 图4-7沿用第三章原图3-8的蓝色 `#7594be`、橙色 `#dc936d`、浅水平网格和柱顶数字样式。左侧Top-1，右侧Top-3，均从0开始，名称与表4-2一致。使用全部240条已有逐样本排序复算，不重新推理或改选种子。第三章原图保持不变。

区间支持研究另提供五组图4-7，保留原三组并追加固定修正与训练选定学习配置，不覆盖历史三组图。用 `python -m scripts.validation.report_gap_study --study outputs/validation/support_gap` 从完成的实验重绘，不启动训练。新研究三种子的搜索图只展示其自身目标，不与不同正则结构的曲线直接比较绝对值。
