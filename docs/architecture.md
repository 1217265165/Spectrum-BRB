# 架构与代码定位

本仓库将算法代码与实验调度、图表、历史材料分开。新的 Python 包名为 `spectrum_brb`，避免依赖研究工作区的 `sys.path` 和带日期的绝对路径。

| 环节 | 当前入口 | 职责 |
|---|---|---|
| 频响到特征 | `features/extraction.py` | 保留原特征提取函数与单频段频率定义 |
| 系统识别 | `inference/system.py` | 冻结 RF、知识通道、动态融合；只接收观测特征 |
| 系统 BRB | `inference/knowledge/` | 分层知识推理、正常锚定和融合基础函数 |
| 16 模块与绑定 | `inference/taxonomy.py` | 幅度 9、频率 3、参考电平 4；先验槽位 01/08 绑定 |
| 参考区间证据 | `inference/reference.py` | 用训练数据估计区间与尺度；推理计算兼容度 |
| 原先验与灵敏度 | `optimization/parameters.py` | 19 存储槽位、18 独立坐标、原目标和投影 |
| 参数进入完整链路 | `inference/runtime.py` | 观测→系统分布→模块证据→候选输出 |
| 当前聚合扩展 | `inference/pooling.py` | 子网共享广义均值；零参数严格退回算术聚合 |
| 联合参数 | `optimization/pool_parameters.py` | 三个聚合强度与三个灵敏度，先验固定 |
| 搜索 | `optimization/pcmaes.py` | 初值纳入选择、训练双指标可行性、原目标、候选秩更新 |
| 仿真 | `simulation/kernels.py`、`simulation/generation.py` | 保留原 16 种频响扰动及样本随机流 |
| 对比方法 | `comparisons/` | 与本方法的推理、优化分离 |
| 指标 | `evaluation/ranking.py` | 完整排名 Top-1、Top-3、MRR、NLL、Brier、错误阶段 |

所有路径相对于 `src/spectrum_brb/`。核心科学计算体来自原文件，迁移映射及原文件 SHA-256 见 `source_manifest.json`。

## 作用边界

系统级知识通道与模块级区间兼容度各有明确实现。当前模块层不学习规则结论信度，也不使用历史固定规则、邻域残差、HistGB 或协方差距离扩展。旧实现的同名 BRB 类不能作为当前链路已使用规则信度聚合的证据。

`SA16Chapter4Runtime` 实现原兼容度链路，`PowerPoolRuntime` 在相同参考区间及支持关系上加入聚合强度。参数初值文件、聚合学习参数和联合学习参数分开保存；命令 `infer` 默认使用初值，必须显式传入文件才能切换配置。

## 训练与推理

当前优化入口使用已经交叉拟合并核验过的 480 条异常训练 OOF 缓存；每条记录带折号，局部温度随折读取。完整观测回放使用同一折对应的冻结模型，并与归档模块分数逐项比较。

公开优化入口不重新拟合上游 RF、参考区间或校准。原有建模和交叉拟合调度入口保留为历史源码记录。若重新构建训练集，需要重新建立合法 OOF；不能把全训练拟合模型的训练内预测冒充 OOF。
