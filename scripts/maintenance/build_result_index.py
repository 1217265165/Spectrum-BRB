"""Build a local navigation page and byte-identical presentation copies. No inference."""
import argparse
from html import escape
from pathlib import Path
import shutil
from spectrum_brb.io import digest, write_json
from spectrum_brb.layout import repository_root, OUTPUT_CATEGORIES


def copy_checked(root, source, target):
    source, target = root/source, root/target
    if not source.is_file():
        raise FileNotFoundError(source)
    sha = digest(source)
    if target.exists() and digest(target) != sha:
        raise FileExistsError('Different destination retained: '+str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)
    if digest(target) != sha:
        raise ValueError('Copy verification failed: '+str(target))
    return dict(source=source.relative_to(root).as_posix(),
                file=target.relative_to(root).as_posix(),sha256=sha)


def build(root):
    out = root/'outputs'
    for category in OUTPUT_CATEGORIES:
        (out/category).mkdir(parents=True, exist_ok=True)
    copies = []
    base = 'outputs/chapters/chapter3/'
    files = ['tables/comprehensive_final.csv']
    files += ['figures/'+name+ext for name in ['system_accuracy','system_macro_f1']
              for ext in ['.png','.svg','.pdf']]
    files += ['figure_source_data/'+name+'.csv' for name in ['system_accuracy','system_macro_f1']]
    for name in files:
        copies.append(copy_checked(root,base+name,'outputs/comparisons/reference/'+name))
    write_json(out/'comparisons/reference/sources.json',dict(
        purpose='Byte-identical display copies, not new experiments',files=copies))

    private = root/'outputs/archive/thesis/reliability_20261229'
    thesis = []
    for name in ['大论文-支持修正与可靠性验证稿.docx','大论文-支持修正与可靠性验证稿.pdf',
                 '论文订正段落.md','修改说明.md']:
        if (private/name).is_file():
            thesis.append(copy_checked(root,(private/name).relative_to(root),
                                      'outputs/chapters/thesis/current/'+name))
    if thesis:
        write_json(out/'chapters/thesis/current/sources.json',dict(
            purpose='Unmodified current delivery copied from archived source',files=thesis))

    sections = [
        ('仿真', [('参考响应与质量统计','simulation/reference/'),
                  ('第二章仿真说明','../docs/chapter2.md')]),
        ('验证', [('当前支持修正研究','validation/support_gap/report.html'),
                  ('原聚合学习归档','validation/pool_baseline/'),
                  ('补充验证','validation/supplementary/'),('运行与复核记录','validation/')]),
        ('对比', [('综合结果表','comparisons/reference/tables/comprehensive_final.csv'),
                  ('系统准确率','comparisons/reference/figures/system_accuracy.png'),
                  ('宏平均 F1','comparisons/reference/figures/system_macro_f1.png'),
                  ('来源清单','comparisons/reference/sources.json')]),
        ('论文章节', [('第二章图2-11','chapters/chapter2/figure2_11/figure2_11.png'),
                     ('第二章全部图件','chapters/chapter2/'),
                     ('第三章全部图件（原风格）','chapters/chapter3/figures/'),
                     ('第四章支持修正定位图','validation/support_gap/figures/figure4_7.png'),
                     ('第四章支持修正搜索图','validation/support_gap/figures/search.png'),
                     ('第四章历史HTML（非最新Word）','chapters/chapter4/chapter4_revised.html')]),
        ('历史归档', [('历史说明','archive/README.md'),('未采用实验','archive/experiments/'),
                     ('旧稿与排版检查','archive/thesis/'),('目录迁移清单','../docs/layout_file_manifest.json')])]
    if thesis:
        sections[3][1][:0] = [(Path(row['file']).name,Path(row['file']).relative_to('outputs').as_posix())
                              for row in thesis if Path(row['file']).suffix in ('.docx','.pdf')]
    blocks=[]
    for title, links in sections:
        items=''.join('<li><a href="'+escape(href,quote=True)+'">'+escape(label)+'</a></li>'
                      for label,href in links if (out/href).exists())
        blocks.append('<section><h2>'+title+'</h2><ul>'+items+'</ul></section>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Spectrum-BRB 结果导航</title>
<style>body{max-width:960px;margin:32px auto;padding:0 22px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#24292f;background:#fff}h1{font-size:26px}h2{font-size:20px;margin:0}section{border-top:1px solid #d8dee4;padding:18px 0}ul{margin:8px 0;padding-left:22px}a{color:#155b91;text-decoration:none}a:hover{text-decoration:underline}p{color:#57606a}footer{border-top:1px solid #d8dee4;padding:16px 0;font-size:14px}</style>
<h1>Spectrum-BRB 结果导航</h1><p>仿真 · 验证 · 对比 · 论文章节 · 历史归档</p>
<p>当前论文以“论文章节”内的 Word / PDF 为准。历史 HTML 保留其原实验口径，不冒称最新稿。</p>
'''+''.join(blocks)+'''<footer>目录整理未改变模型、数据、图件或论文内容。展示副本附来源哈希；新运行按用途归档。</footer></html>'''
    (out/'index.html').write_text(page,encoding='utf-8')
    print('Index: '+str(out/'index.html'))
    print('Verified display copies: '+str(len(copies)+len(thesis)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=repository_root())
    args=parser.parse_args()
    build(args.root.resolve())


if __name__=='__main__':main()
