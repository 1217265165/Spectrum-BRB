# 第二章：仿真、特征与图件

第二章可以独立运行，不依赖第四章优化。需要区分生成新训练样本、复算已保存统计和单独绘图。

在仓库根目录执行，输出目录使用新名称：

```bash
# 复算600条训练样本的四项质量统计、箱线分位数
spectrum-brb chapter2 --action verify --output outputs/ch2_check
# 只重绘四项质量指标箱线图
spectrum-brb chapter2 --action plot --figure quality --output outputs/ch2_quality
# 只重绘16模块代表性频响残差图
spectrum-brb chapter2 --action plot --figure responses --output outputs/ch2_responses
# 健康实测/RRS/包络图需要本机健康基准，不在公开仓库中
spectrum-brb chapter2 --action plot --figure healthy --baseline data/private/baseline_artifacts.npz --output outputs/ch2_healthy
# 用健康基准生成训练样本，不生成或读取预留测试集
spectrum-brb simulate --baseline data/private/baseline_artifacts.npz --output data/generated/train
```

`--figure all` 生成上述三组图，需要 `--baseline`。每组输出SVG、PDF、600 dpi PNG、预览图、来源哈希与面板尺寸检查。图号由正文指定，不捆绑旧稿编号。

| 工作 | 位置 |
|---|---|
| 健康基准、16模块扰动生成 | `src/spectrum_brb/simulation/` |
| 频响特征提取函数 | `src/spectrum_brb/features/` |
| 独立统计复核 | `src/spectrum_brb/evaluation/chapters.py` |
| 独立绘图 | `src/spectrum_brb/visualization/chapters.py` |
| 冻结仿真协议 | `configs/simulation_source.json` |
| 600条逐样本质量指标、代表性频响、箱线数据 | `results/chapter2/data/` |
| 原稿图件原样归档 | `results/chapter2/figures/` |

质量指标归档使用全部820个频点；模块代表性残差图排除首尾各2点，仅展示816点。这两种范围不能混写。`verify` 从已保存的逐样本指标复算统计量，不宣称重新计算了原始曲线的全部指标。

原始64条健康测量记录仍留在原工作区的 `Output/baseline_artifacts.npz`，可将其绝对路径传给 `--baseline`，不必复制或上传。公开仓库保留代表性曲线及汇总，不包含全部原始健康记录。

来源池隔离不等于跨设备验证，共享RRS/包络的边界见[补充分析](supplementary_analysis.md)。
