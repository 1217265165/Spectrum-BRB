# 冻结模型

`frozen/` 是当前完整训练模型的 RF、系统/参考配置和局部温度策略；`training_folds/` 为对应三折的隔离模型。它们用于回放与新观测推理，不因整理而重新拟合。

RF pickle 来自本项目已知本地归档，仅加载可信文件。兼容版本为 scikit-learn 1.3.2。旧版解释器或其他 sklearn 版本不能保证反序列化和逐分数一致。

参数单独保存在 `configs/inference_initial.json`、`inference_pool.json`、`inference_joint.json`，默认使用初值。模型输出属于当前仿真研究范围，没有新的预留测试验收结论。
