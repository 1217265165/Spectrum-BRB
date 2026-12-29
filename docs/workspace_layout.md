# 目录与运行入口

## 五类输出

| 目录 | 内容 | 新运行默认位置 |
|---|---|---|
| `outputs/simulation/` | 16模块参考响应、训练质量统计 | `runs/<时间>/` |
| `outputs/validation/` | 完整推理、定位验证、训练选参研究与指标复核 | `inference/`、`checks/`、`runs/` |
| `outputs/comparisons/` | HBRB与对比方法的展示表和图 | `runs/<时间>/` |
| `outputs/chapters/` | 第二、三、四章图表及论文交付 | `chapterN/runs/`、`thesis/current/` |
| `outputs/archive/` | 未采用试验、旧稿旧图、QA及中间文件 | 按实验、图、论文、QA分类 |

本机总入口为 `outputs/index.html`，公开索引为[outputs/README.md](../outputs/README.md)。最新论文交付放 `chapters/thesis/current/`，不需要从日期目录猜测哪版最新。

`outputs/comparisons/reference/`是第三章对比图表的展示副本，源文件及哈希记录在 `sources.json`，不是另一次实验。论文交付目录也记录来源哈希。

## 代码职责

```text
src/spectrum_brb/
  inference/      主链路、知识通道、模块证据与完整入口
  optimization/   参数定义、联合目标、约束、P-CMA-ES
  simulation/     仿真、生成核、生成入口
  features/       频响特征
  comparisons/    对比方法，与本方法分离
  evaluation/     排名、分布指标、配对核验
  visualization/  章节绘图
scripts/
  simulation/ validation/ figures/ thesis/ maintenance/
```

`configs/`、`models/`、`data/`是配置、模型和输入，不与输出混放。历史源码在 `archive/source/`；路径调整前的文本快照在 `archive/layout_20261229/`，只用于溯源，不作为运行入口。

## 第二章独立运行

```powershell
spectrum-brb chapter2 --action verify
spectrum-brb chapter2 --action plot --figure quality
spectrum-brb chapter2 --action plot --figure responses
spectrum-brb chapter2 --action plot --figure healthy --baseline data/private/baseline_artifacts.npz
```

原统计数据位于 `outputs/simulation/reference/`，原章图及新版图2-11位于 `outputs/chapters/chapter2/`。健康基准缺失时不伪造替代数据。

## 第三章与对比

```powershell
spectrum-brb infer --input examples/observed_features.json
spectrum-brb chapter3 --action verify
spectrum-brb chapter3 --action plot --figure module-performance
spectrum-brb chapter3 --action plot --figure routing
spectrum-brb compare --data data/private/comparison_matrices.npz
```

第三章图与风格不变。`compare`需要明确提供矩阵，和既有结果复算是两件事。

## 第四章与归档复核

```powershell
spectrum-brb verify
spectrum-brb paper-figures --figure 4-6
python -m scripts.validation.verify_gap_study --prepared outputs/validation/support_gap/preflight_roundtrip --run outputs/validation/support_gap/experiment --output outputs/validation/checks/support_gap_check.json
python -m scripts.validation.verify_gap_reliability --parent outputs/validation/support_gap --study outputs/archive/experiments/gap_reliability_20261229
```

新搜索必须显式执行 `optimize`或 `run_gap_*`。命令默认创建新的带时间标识目录，显式 `--output`仍可指定；已存在输出不覆盖。

## 迁移与完整性

- [目录迁移计划](layout_plan.json)给出旧目录与新目录的关系。
- [公开文件清单](layout_file_manifest.json)记录搬迁前 SHA-256。
- `outputs/archive/maintenance/layout_before.json`还记录本机私有输出，不公开上传。
- 实验 JSON、CSV、NPZ、参数、图像和 Word 内容不因整理重写，只修正当前代码和说明中的路径引用。
- 历史协议保留原路径与哈希；`layout.verify_archived_hash`核对现存数据或显式保存的原代码/文档快照。快照证明来源，当前计算另做回归测试，不将二者混称为原代码从未改变。
- 被占用旧 Word 不强制关闭或删除。关闭后运行 `./scripts/maintenance/finish_open_documents.ps1`，把保留原件移入归档，已有副本不覆盖。

Git默认排除新运行目录和个人Word，已有公开结果明确跟踪。发布前运行 `python -m scripts.maintenance.check_repository`，不要强制添加整个 `outputs`。
