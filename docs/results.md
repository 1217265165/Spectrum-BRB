# 结果与来源

最新论文快照源于 `sa16_pool_thesis_revised_20261214_223107`，图文最后修改于 2026-12-17。Word 附件中的聚合优化表述与该快照相符。

| 内容 | 发布位置 | 原归档 |
|---|---|---|
| 正文、附录、所有当前图 | `results/chapter4/` | `sa16_pool_thesis_revised_20261214_223107` |
| 主对照性能与全部种子 | `results/archived_runs/performance.csv` | `sa16_pool_sensitivity_fulltrain_20261213_200009` |
| 仅聚合三次搜索 | `results/archived_runs/controls/` | 全训练归档复用的 `sa16_power_pool_20261213_143904` |
| 联合三次搜索 | `results/archived_runs/runs/` | `sa16_pool_sensitivity_fulltrain_20261213_200009` |
| 逐样本预测 | `results/archived_runs/predictions/` | 同上，480 OOF / 240 开发，分别保留 |
| 逐样本配对 | `results/archived_runs/paired_predictions.csv` | 同上 |
| 同起点同步/交替补充对照 | `results/chapter4/data/` | `sa16_pool_alternating_20261214_153019` |

正文 `data/performance.csv` 包含延续对照，`data/original_performance.csv` 对应主参数化比较。不要把两个表拼成独立重复试验。全部百分比来自对应预测，不混用旧 400/800 条样本结果。

仅聚合学习开发 Top-3 恢复 8 条、新增 2 条，净增 6 条；Top-1 恢复 2 条、新增 3 条，净减 1 条。联合组训练目标更低，但开发定位低于仅聚合组。种子由训练目标选定，不能根据本表换种子。

开发集多次用于方法研究，所有上述成绩均按开发结果解释。当前方法没有达到“首位保持且前三超过 90%”。仓库整理只改工程组织及路径，不添加性能结论。

HTML/Markdown 中历史实验位置引用属于来源记录；本仓库的可浏览附件以相邻的 `data/`、`figures/` 和附录为准。科学内容未重写，源文件哈希见 `source_manifest.json`。
