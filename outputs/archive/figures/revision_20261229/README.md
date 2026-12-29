# 图2-11与图4-6论文排版修订

本目录仅含既有数据重绘，不是新实验。旧版图件与结果不覆盖。

## 图2-11

![16模块残差响应](figure2_11_preview.png)

[SVG](figure2_11.svg) · [600 dpi PNG](figure2_11.png) · [PDF](figure2_11.pdf) · [绘图数据](figure2_11_data.csv)

沿用原代表样本，残差为响应幅度减RRS。每条曲线按旧图口径去掉首尾各两个频点，保留816点。横轴一致，纵轴独立标注且包含零；没有对每个模块做幅值归一化，也没有用曲线形态证明分类准确性。

## 图4-6

![训练目标变化](figure4_6_preview.png)

[SVG](figure4_6.svg) · [600 dpi PNG](figure4_6.png) · [PDF](figure4_6.pdf) · [三种子逐代数据](figure4_6_seed_data.csv) · [均值与标准差](figure4_6_summary.csv)

左图为每代采样候选平均目标，右图为按冻结训练比较规则保留的历史配置目标。两图均汇总全部三个种子；图中不叠加误差带，离散度由配套数据保留。不把求解器秩当目标，不画第0代搜索点，不补造波动。两面板使用相同纵轴范围。

完整代码见[绘图入口](../../../../src/spectrum_brb/visualization/paper_revision.py)。命令为 `spectrum-brb paper-figures --output outputs/new_figures`。

## 核验

`figure_contract.json`记录统计口径、数据范围和绘图源码哈希；各图的`.source.json`记录输入哈希，`.alignment.json`记录实际绘图区对齐，`collision2.json`与`collision4.json`记录PDF碰撞检查。

字号实际最小为7.8 pt和8 pt，中文宋体、英文及数字Times New Roman。静态检查器不能跟踪共用导出函数，且默认偏好无衬线字体；本图沿用论文要求的衬线字体，以实际PDF字体、导出文件和布局检查为准。Word按156毫米宽度插图，未压缩到单栏小图尺寸。

新增训练诊断见[说明](../../../../docs/chapter4_improvement_diagnosis.md)。没有改变参数选择、正式模型、开发或测试记录。私有论文Word不在公开仓库中。
