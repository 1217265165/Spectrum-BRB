# Spectrum-BRB

频谱分析仪分层故障诊断与投影约束 P-CMA-ES 参数学习。

本仓库由 FMFD_4 研究工作区整理，现行代码对应 2026-12-17 更新的第四章图文稿。系统层融合随机森林与 BRB 知识通道；模块层使用训练参考区间兼容度、子网共享聚合、模块先验、证据灵敏度和路径混合输出候选排序。

当前第四章比较第三章固定参数基线、仅聚合学习和聚合与灵敏度联合学习。模块兼容度聚合没有被重新命名为规则结论信度学习。原先验/灵敏度参数工具仍保留；历次未采用扩展不进入默认推理链路。

## 从这里开始

```bash
git clone https://github.com/1217265165/Spectrum-BRB.git
cd Spectrum-BRB
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m unittest discover -s tests
spectrum-brb verify
```

验证命令重算已保存预测与六次运行的选定参数，不启动训练、不读取预留测试集。输出写入被 Git 忽略的 `outputs/`。归档 RF 使用 scikit-learn 1.3.2，建议使用 Python 3.9–3.11 和锁定依赖。

## 目录

```text
src/spectrum_brb/
  inference/           # 本方法：系统识别、门控、模块评分、完整推理
    knowledge/         # 系统级 BRB 知识通道
  optimization/        # 原参数定义、投影、目标、P-CMA-ES、聚合参数
  simulation/          # 健康基准构建、16 模块仿真、训练样本生成
  features/            # 频响特征提取
  comparisons/         # HCF、BRB-P、BRB-MU、DBRB、A-IBRB 对比实现
  evaluation/          # Top-K、MRR、分布指标、归档复算
  visualization/       # 第二、三章独立绘图及第四章真实搜索图
configs/               # 初值、选定参数、优化与仿真协议
models/                # 训练得到的冻结 RF/知识/局部参考与折内模型
data/training/         # 600 条训练样本的特征与来源清单
data/training_oof/     # 480 条异常训练折外缓存、折号与隔离记录
data/development/      # 已有开发划分特征与来源清单，不含预留测试
results/chapter2/      # 训练质量统计、代表性频响与原稿图件
results/chapter3/      # 逐样本预测、对照表及原稿图件
results/supplementary_20261229/ # 全种子、配对、同温度门控和来源核对
results/chapter4/      # 第四章归档 HTML/Markdown、图件与绘图数据
results/figure_revision_20261229/ # 图2-11、图4-6的论文排版新版
results/figure47_revision_20261229/ # 图4-7与第三章同风格，附生成核检查
results/archived_runs/ # 两组各三种子的全部候选、更新记录和既有预测
archive/               # 历史入口源码及研究源码清单，不作为默认入口
docs/                  # 架构、复现、结果来源、补充实验待办
tests/                 # 参数、门控、聚合、迁移与完整入口测试
```

[第四章归档 Markdown](results/chapter4/chapter4_revised.md) · [归档带图 HTML](results/chapter4/chapter4_revised.html) · [附录](results/chapter4/appendix.md) · [架构与代码定位](docs/architecture.md) · [复现说明](docs/reproducibility.md) · [整理清单](docs/migration.md)

下载或克隆后在浏览器直接打开第四章 HTML。GitHub 文件页展示 HTML 源码；本次没有启用网站托管。

[第二章独立运行](docs/chapter2.md) · [第三章独立运行](docs/chapter3.md) · [单图重绘索引](docs/figures.md) · [补充证据](docs/supplementary_analysis.md)

**2026-12-29图件更新：** [图2-11与图4-6新版及原始数据](results/figure_revision_20261229/README.md) · [第四章提升空间核查](docs/chapter4_improvement_diagnosis.md)。两图已写入本地另存的论文Word；此处保留旧HTML快照，避免将历史稿混称为本次Word修订。

**图4-7追加修订：** [与第三章一致的双面板图、复算数据及生成核检查](results/figure47_revision_20261229/README.md)。第三章原图、样本、模型及选定参数不变；新图不代表新增定位收益。

**最新受控研究与论文修订：** [区间内支持修正实验](results/support_gap_study_20261229/README.md) · [结果HTML](results/support_gap_study_20261229/report.html) · [图2-11残差与形状新版](results/figure211_revision_20261229_final/README.md)。训练规则选定配置的开发Top-1为65.42%、Top-3为86.25%，均高于第三章基线；未达到90%。未改动仿真样本，默认推理仍保持原版本。该研究为新增证据修正，不冒称原模型等价实现。

**后续小调整验证：** [冻结支持模型后的原灵敏度学习](results/gap_sensitivity_20261229/README.md) · [结果HTML](results/gap_sensitivity_20261229/report.html)。只开放三个原灵敏度，三种子共2880个新候选均未带来可采用更新，未再次评价开发集。保留上条65.42%/86.25%结果；本地论文仅补充不采用这一调整的依据，未替换图表或模型。

**支持可靠性验证：** [完整结果与实现](results/gap_reliability_20261229/README.md) · [结果HTML](results/gap_reliability_20261229/report.html)。仅学习三个子网共享的间隙可靠性系数，三个种子共2880个新候选均未增加训练命中。固定最大修正改变33条样本的分数，但完整排序不变；未进入开发评价。继续采用上述65.42%/86.25%的已有研究结果，不替换默认模型。

## 常用入口

```bash
# 从观测特征执行完整冻结推理；默认第三章初值
spectrum-brb infer --input examples/observed_features.json --output outputs/prediction.json

# 使用训练选定的聚合参数
spectrum-brb infer --parameters configs/inference_pool.json --input examples/observed_features.json --output outputs/pool_prediction.json

# 从全部六次既有候选日志重绘搜索图，输出 SVG/PDF/600 dpi PNG/CSV
spectrum-brb plot --output outputs/figures

# 重绘论文新版图2-11、图4-6、图4-7；用 --figure 指定编号可单独生成
spectrum-brb paper-figures --output outputs/paper_figures

# 第二、三章独立复核和绘图，不启动第四章寻优
spectrum-brb chapter2 --action verify --output outputs/ch2_check
spectrum-brb chapter2 --action plot --figure quality --output outputs/ch2_quality
spectrum-brb chapter3 --action verify --output outputs/ch3_check
spectrum-brb chapter3 --action plot --figure routing --output outputs/ch3_routing
spectrum-brb supplement --output outputs/supplement

# 显式启动训练折外 P-CMA-ES：三个种子，各 80 代、种群 12
spectrum-brb optimize --mode pool --output outputs/pool_run
spectrum-brb optimize --mode joint --output outputs/joint_run

# 用本地健康基准生成训练样本；原始测量记录未公开
spectrum-brb simulate --baseline data/private/baseline_artifacts.npz --output data/generated/train

# 运行现有对比适配器；输入矩阵约定见文档
spectrum-brb compare --data data/private/comparison_matrices.npz --output outputs/comparison.json
```

命令行帮助：`spectrum-brb --help`。新输出目录必须不存在，避免覆盖历史。优化与数据生成命令不会在安装、测试或 `verify` 时自动执行。

## 已有结果

以下为相同 240 条异常开发样本上的历史完整链路结果，不是预留测试性能。所有预定种子均在归档中；表中配置由训练规则选定。

| 配置 | Top-1 / % | Top-3 / % | MRR |
|---|---:|---:|---:|
| 第三章固定基线 | 64.58 | 83.33 | 0.7538 |
| 仅聚合学习 | 64.17 | 85.83 | 0.7611 |
| 聚合与灵敏度联合学习 | 63.75 | 85.00 | 0.7566 |

仅聚合学习增加前三覆盖，同时首位净少 1 条；没有宣称两项指标同时提高或达到 90%。整理仓库不改变这些实验结论。详见 [结果来源与评价边界](docs/results.md)。

最新独立研究版本增加固定间隙修正（66.67% / 84.58%）和间隙与聚合P-CMA-ES学习（65.42% / 86.25%）。后者相对第三章首位净增2条、前三净增7条；相对固定修正仍有首位与前三的取舍。主结果使用训练目标选中的20261105，不使用开发Top-3更高的20261103。全部三种子、2880个候选及逐样本结果完整发布。

## 数据与版本边界

发布内容包括训练特征、训练折外缓存、既有开发预测、冻结模型和当前论文图表。原始仪器健康记录、预留测试样本、Word 草稿、聊天记录、账号信息、IDE 缓存及大批历史输出保留在本地，不纳入仓库。

现有对比适配器是研究代码中的文献启发实现，不等同于各论文作者的官方实现；具体限制见 [对比方法](docs/comparisons.md)。本仓库尚未指定开源许可证，公开可见不等同于授予任意再分发许可。
