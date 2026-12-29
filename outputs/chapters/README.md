# 论文章节

| 内容 | 位置 |
|---|---|
| 第二章原图与数据 | [chapter2/](chapter2/) |
| 图2-11精修版及源数据 | [chapter2/figure2_11/](chapter2/figure2_11/) |
| 第三章原风格图表 | [chapter3/](chapter3/) |
| 第四章图件及源数据（不含论文正文） | [chapter4/](chapter4/) |
| 当前支持修正定位图 | [figure4_7.png](../validation/support_gap/figures/figure4_7.png) |
| 对应训练搜索图 | [search.png](../validation/support_gap/figures/search.png) |

最新本机 Word/PDF 放在 `thesis/current/`，由 `python -m scripts.maintenance.build_result_index` 从最后交付版复制并核对哈希，不修改正文。个人论文不公开上传。

第四章HTML、Markdown正文及附录仅保留本机，不纳入公开仓库。其他历史图在 [archive/figures/](../archive/figures/)；旧论文与排版检查也只保留在本机 `archive/thesis/`。

单章新图与检查默认写入 `chapter2/runs/`、`chapter3/runs/`、`chapter4/runs/`；跨章节整套绘图写入 `combined_runs/`。

[总导航](../README.md)
