# Spectrum-BRB

频谱分析仪分层故障诊断研究代码。当前工作目录为 `Spectrum-BRB`；相邻 `FMFD_4` 保留历史研究工作区，不再向其中追加整理版输出。

## 从这里开始

- [目录与运行入口](docs/workspace_layout.md)：代码在哪里、结果在哪里、如何单独运行。
- [结果导航](outputs/README.md)：仿真、验证、对比、论文章节、历史归档五类。
- 本机双击 `outputs/index.html`，可直接打开最新 Word、第二至四章图件和结果。
- 最新 Word 统一放在 `outputs/chapters/thesis/current/`；仅在本机保留，不公开上传。

## 代码分类

| 内容 | 位置 |
|---|---|
| 本方法主推理链路、系统知识与模块证据 | `src/spectrum_brb/inference/` |
| 参数化、目标函数、投影和 P-CMA-ES | `src/spectrum_brb/optimization/` |
| 数据仿真与生成 | `src/spectrum_brb/simulation/` |
| 频响特征提取 | `src/spectrum_brb/features/` |
| 文献对比适配器 | `src/spectrum_brb/comparisons/` |
| 指标计算及归档复核 | `src/spectrum_brb/evaluation/` |
| 第二至四章绘图 | `src/spectrum_brb/visualization/` |
| 实验、绘图、Word 与维护脚本 | [scripts 分类索引](scripts/README.md) |

核心计算不放在绘图或 Word 脚本中；历史源码在 `archive/`，不是默认执行入口。

## 统一输出

```text
outputs/
  simulation/    仿真参考响应、质量统计、新生成样本
  validation/    推理、定位验证、采用的支持修正研究、复核
  comparisons/   对比表、对比图、新对比运行
  chapters/      chapter2、chapter3、chapter4、thesis/current
  archive/       未采用试验、旧图、旧稿、QA、中间文件
```

不再同时维护一个平铺的 `results/`。公开参考结果已迁到上述位置；新运行和个人 Word 仍默认不纳入 Git。旧目录、原文件哈希和归档来源均可追溯，见[迁移说明](docs/workspace_layout.md#迁移与完整性)。

## 运行

在仓库根目录、已安装依赖的环境中执行；`--output` 可省略，程序自动生成对应分类下的新运行目录，并打印路径。

```powershell
python -m pip install -e .
spectrum-brb paths

# 第三章主链路：输入仅为观测特征
spectrum-brb infer --input examples/observed_features.json

# 第二、三章独立复核，不启动第四章寻优
spectrum-brb chapter2 --action verify
spectrum-brb chapter3 --action verify

# 单图重绘，第三章原绘图风格保留
spectrum-brb chapter2 --action plot --figure quality
spectrum-brb chapter3 --action plot --figure module-performance
spectrum-brb paper-figures --figure 4-6

# 已有实验指标复算
spectrum-brb verify
spectrum-brb supplement

# 以下是显式的新实验入口，本次目录整理没有执行
spectrum-brb simulate --baseline data/private/baseline_artifacts.npz
spectrum-brb compare --data data/private/comparison_matrices.npz
spectrum-brb optimize --mode pool
```

仿真需要本地健康基准；比较需要约定的训练/评价矩阵。没有这些输入时程序明确报错，不用随机示例代替真实实验。完整上游重新训练不包含在以上冻结模型复核中。

## 当前结果

[支持修正研究](outputs/validation/support_gap/report.html)采用训练规则选定配置，开发 Top-1 为 **65.42%**、Top-3 为 **86.25%**；第三章为 64.58%、83.33%。两项分别净增2条、7条，未达到90%。默认正式模型仍保留第三章版本。

后续灵敏度及可靠性调整没有新增可采用收益，保存在[历史试验索引](outputs/archive/README.md)，不与上述结果混写。论文的Word、整篇PDF、章节HTML/Markdown正文、附录及含正文段落的Word编辑脚本仅保留在本机，不纳入公开仓库。公开的PDF仅为实验图件。

## 文档与验证

[第二章](docs/chapter2.md) · [第三章](docs/chapter3.md) · [单图索引](docs/figures.md) · [架构](docs/architecture.md) · [复现](docs/reproducibility.md) · [对比方法](docs/comparisons.md)

```powershell
python -m unittest discover -s tests -v
python -m scripts.maintenance.check_repository
python -m scripts.maintenance.check_publication
python -m scripts.maintenance.build_result_index
```

本次仅整理代码入口、路径与输出，不训练、不重新生成实验数据、不重画论文图、不修改 Word 内容、不读取预留测试集。原始健康测量、预留测试、Word、账号信息和缓存不公开。公开可见不代表已授予再分发许可；本仓库尚未指定许可证。

[公开范围与论文防误上传检查](docs/publication.md)。本地论文和私有历史备份不上传GitHub。
