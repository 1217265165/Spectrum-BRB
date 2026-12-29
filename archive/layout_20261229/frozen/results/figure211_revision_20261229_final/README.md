# 图2-11：从微型曲线改为可比较的响应结构

![论文插图预览](figure2_11_preview.png)

- 左：16模块×816频点的原始残差。所有模块共用以零为中心的分段线性色标，负侧−0.18至0 dB为蓝，正侧0至0.10 dB为橙。
- 中：全频段残差均值，反映幅度偏移。
- 右：减去各自均值后的形状RMS，明确采用对数坐标以显示数量级差异。
- 残差色标的零点为浅色，不截掉任何实际幅值；不进行逐模块归一化或曲线平滑。
- 原代表样本、频点和第三章图件未变。单条代表响应不能证明模块定位准确率。

[600 dpi PNG](figure2_11.png) · [SVG](figure2_11.svg) · [PDF](figure2_11.pdf) · [逐频点数据](figure2_11_data.csv) · [均值与形状数据](figure2_11_summary.csv) · [碰撞检查](collision_audit.json)

图宽约156 mm用于Word；中文宋体、英文数字Times New Roman。实际PDF文字最小8 pt。
代码入口：`spectrum-brb paper-figures --figure 2-11 --output outputs/新目录`。
