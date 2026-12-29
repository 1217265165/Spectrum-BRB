# 第三章：冻结推理、对照与图件

第三章冻结模型可以独立推理，不需要运行第四章P-CMA-ES。冻结预测复算和图件也已提供独立入口。

```bash
# 观测特征到系统识别、动态门控、模块评分和排序
spectrum-brb infer --input examples/observed_features.json --output outputs/ch3_prediction.json
# 逐样本复核系统300条、模块240条的性能与门控对照
spectrum-brb chapter3 --action verify --output outputs/ch3_check
# 重绘全部第三章实验图
spectrum-brb chapter3 --action plot --output outputs/ch3_figures
# 只画指定图
spectrum-brb chapter3 --action plot --figure routing --output outputs/ch3_routing
spectrum-brb chapter3 --action plot --figure module-performance --output outputs/ch3_modules
```

`--figure` 支持 `system-accuracy`、`system-macro-f1`、`system-cm`、`module-cm`、`module-performance`、`routing`、`efficiency`、`all`。每组有SVG/PDF/600 dpi PNG和来源记录，不触发拟合或选参。

| 环节 | 位置 |
|---|---|
| 特征到完整排序 | `src/spectrum_brb/inference/pooling.py` |
| 原分层运行时 | `src/spectrum_brb/inference/` |
| 系统BRB知识通道 | `src/spectrum_brb/inference/knowledge/` |
| 冻结RF、参考量和配置 | `models/frozen/` |
| 第三章初值 | `configs/inference_initial.json` |
| 五个文献启发对比实现 | `src/spectrum_brb/comparisons/` |
| 逐样本预测、表格和旧图 | `results/chapter3/` |

系统层知识通道与模块层区间兼容度聚合分开表述，不把当前模块评分改名为可学习规则结论信度。

## 同温度门控对照

旧表中 `AllCandidates` 使用未校准局部分数，不能和校准后的门控组作单因素比较。新增复核固定温度，使用原已归档预测，不重新选参数：

| 策略 | Top-1/% | Top-3/% | 真实模块覆盖/% | 平均候选数 |
|---|---:|---:|---:|---:|
| AllCalibrated | 25.00 | 55.83 | 100.00 | 16.0000 |
| HardCalibrated | 66.25 | 82.50 | 85.83 | 6.7125 |
| CalibratedNoLift | 64.58 | 83.33 | 100.00 | 9.2625 |

软门控相对硬路由：Top-3恢复13条、新增11条错误；Top-1恢复4条、新增8条错误。新增候选资格不等于新增命中。分母均为全部240条异常样本。

## 可复现范围

现支持完整冻结推理、归档对照结果逐样本复算、独立绘图。`compare` 可在明确给定的训练/评价矩阵上运行对比适配器，见[对比说明](comparisons.md)。

**尚未提供“一条命令从零重训第三章全部模型及校准”的入口。** 既有RF和折内模型来源保存在发布清单；不以复算预测冒充新训练。完整从零重建需按合法折内拟合协议另行接入，本次未执行。

验证集曾用于第三章配置与前期方法研究，以上是开发评价，不是未使用过的独立测试成绩。
