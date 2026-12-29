# 结果与来源

最新论文快照源于 `sa16_pool_thesis_revised_20261214_223107`，图文最后修改于 2026-12-17。Word 附件中的聚合优化表述与该快照相符。

| 内容 | 发布位置 | 原归档 |
|---|---|---|
| 原第四章正文、附录和图件快照（非最新Word） | `outputs/chapters/chapter4/` | `sa16_pool_thesis_revised_20261214_223107` |
| 主对照性能与全部种子 | `outputs/validation/pool_baseline/performance.csv` | `sa16_pool_sensitivity_fulltrain_20261213_200009` |
| 仅聚合三次搜索 | `outputs/validation/pool_baseline/controls/` | 全训练归档复用的 `sa16_power_pool_20261213_143904` |
| 联合三次搜索 | `outputs/validation/pool_baseline/runs/` | `sa16_pool_sensitivity_fulltrain_20261213_200009` |
| 逐样本预测 | `outputs/validation/pool_baseline/predictions/` | 同上，480 OOF / 240 开发，分别保留 |
| 逐样本配对 | `outputs/validation/pool_baseline/paired_predictions.csv` | 同上 |
| 同起点同步/交替补充对照 | `outputs/chapters/chapter4/data/` | `sa16_pool_alternating_20261214_153019` |

正文 `data/performance.csv` 包含延续对照，`data/original_performance.csv` 对应主参数化比较。不要把两个表拼成独立重复试验。全部百分比来自对应预测，不混用旧 400/800 条样本结果。

仅聚合学习开发 Top-3 恢复 8 条、新增 2 条，净增 6 条；Top-1 恢复 2 条、新增 3 条，净减 1 条。联合组训练目标更低，但开发定位低于仅聚合组。种子由训练目标选定，不能根据本表换种子。

开发集多次用于方法研究，所有上述成绩均按开发结果解释。当前方法没有达到“首位保持且前三超过 90%”。仓库整理只改工程组织及路径，不添加性能结论。

HTML/Markdown 中历史实验位置引用属于来源记录；本仓库的可浏览附件以相邻的 `data/`、`figures/` 和附录为准。科学内容未重写，源文件哈希见 `source_manifest.json`。

## 2026-12-29区间内支持研究

[完整结果与协议](../outputs/validation/support_gap/README.md)单独存放，未修改以上归档。
新机制保留原区间及区间外匹配，只对由训练参考估计的区间内部无观测间隙降低支持。
学习器仍是投影约束P-CMA-ES，六维分别为三个子网聚合强度与三个间隙强度。

训练选定种子20261105：开发Top-1=65.42%、Top-3=86.25%、MRR=0.7692；
相对第三章基线净增2条首位和7条前三。不是开发最高种子（20261103的Top-3为87.92%）。
固定修正本身为66.67%/84.58%，因此优化相对固定修正提高前三、降低首位；
不能把组合相对原模型的双指标收益全部归因于优化器。

原始仿真数据、正式模型和预留测试均未改动。开发评价不是独立测试，三种子重复同一批样本。
新参数化未单独消融正则、投影或对比其他求解器，不宣称其独立性能贡献。

## 支持修正后的灵敏度配套检查

[完整记录](../outputs/archive/experiments/gap_sensitivity_20261229/README.md)冻结上述训练选定rho、eta，
只学习原有三个gamma。保持原目标、gamma正则中心、边界与步长，不加评分器。
三个种子各960个新候选，仅1个满足本轮初值的训练双指标要求，但目标更差；
全部保留初值。训练阶段停止，没有新增开发预测或替换已有参数。
这不证明整个参数空间没有改善解，也不能把最高训练Top-3候选的首位损失隐去。
本地论文另存版仅在4.3增加一段实验说明，原图表与已有开发结果全部保留。
