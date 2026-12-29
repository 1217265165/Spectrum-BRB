# 脚本分类

日常操作优先使用根目录 README 中的 `spectrum-brb` 命令。以下目录放专门研究和维护入口，不再将所有脚本平铺。

| 文件夹 | 用途 | 入口示例 |
|---|---|---|
| `simulation/` | 仿真生成核的信息检查 | `python -m scripts.simulation.check_simulation_information --help` |
| `validation/` | 支持修正研究、复核、归因与报告 | `python -m scripts.validation.verify_gap_study --help` |
| `figures/` | 将既有图件接入 Word 的补丁生成 | `python -m scripts.figures.prepare_response_figure --help` |
| `thesis/` | 论文补丁、提取、Word 渲染及检查 | `python -m scripts.thesis.inspect_thesis --help` |
| `maintenance/` | 仓库检查、结果导航、目录迁移 | `python -m scripts.maintenance.check_repository` |

Python 专用脚本统一用 `python -m scripts.分类.文件名`，在仓库根目录运行。PowerShell 工具使用完整相对路径，例如 `./scripts/thesis/render_word.ps1`。

## 入口边界

- `run_gap_*`会启动新搜索，不能用来查看旧结果。
- `verify_gap_*`复算归档，不搜索。可靠性复核默认另存到验证目录，不覆盖原研究记录。
- `report_gap_*`从已完成研究生成图表与说明，不是新实验。
- `organize_layout.ps1`、`rewrite_layout_references.py`是一次性迁移工具，有重复执行保护。
- `build_result_index`可重复运行，更新导航和已有结果的展示副本，不训练。
- `verify_layout`核对迁移后的公开结果与原始哈希；加 `--local`核对本机论文等未公开文件。
- `finish_open_documents.ps1`在旧Word关闭后收尾归档，不强制关闭文档、不覆盖已保存副本。

完整观测到排序的推理代码在 `src/spectrum_brb/inference/`。
