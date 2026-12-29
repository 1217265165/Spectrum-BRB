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

以上命令均以 `spectrum-brb` 开头，并加 `--output outputs/新目录`。第四章其余冻结图及源数据见 `results/chapter4/` 和[第四章正文](../results/chapter4/chapter4_revised.md)。流程示意图不属于实验绘图命令。

输出SVG、PDF、600 dpi PNG，不插值补造曲线、不平滑替换原记录。`.source.json` 说明来源；同组面板尺寸检查在 `.alignment.json`。仅健康图依赖私有实测基准。

新图和旧稿图分目录保存。论文改用同温度门控表时，应使用 `routing` 新图，而不是旧未校准对照。
