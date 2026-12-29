# 公开范围

公开仓库用于研究代码、可复核实验结果和独立图件，不用于发布个人学位论文。

## 仅保留本机

- 大论文 Word、整篇 PDF 和其他编辑格式。
- 章节 HTML、Markdown 正文、正文附录及修订说明。
- 含论文段落的 Word 编辑模板与图件替换脚本。
- `outputs/chapters/thesis/`、本机旧稿和排版检查。

普通运行说明、实验报告、指标表、图件 PDF 仍可公开；它们与论文正文分开。

## 防误上传

`.gitignore`排除论文及模板路径。提交前检查还会拒绝被强制加入索引的上述文件：

```powershell
python -m scripts.maintenance.check_publication
git config core.hooksPath .githooks
```

CI再次执行公开范围检查。`check_publication --history`可以检查当前所有引用可达的历史路径；它不代表GitHub服务器缓存或他人已有副本也已消失。

旧来源清单只保留路径与哈希，不含论文正文。公开核验明确排除仅存本机的论文条目；`verify_layout --local`仍核对本机保留的文件。

不要把清理历史前的分支重新合并或推送，否则会重新引入论文文件。
