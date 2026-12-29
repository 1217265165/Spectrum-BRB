"""Check relocated scientific bytes, source snapshots, display copies and local links."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
from spectrum_brb.io import digest, read_json, write_json
from spectrum_brb.layout import repository_root, OUTPUT_CATEGORIES
from scripts.maintenance.publication_policy import private_thesis_path


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k in ('href','src') and v)


def verify(root, local=False):
    manifest=root/('outputs/archive/maintenance/layout_before.json' if local else 'docs/layout_file_manifest.json')
    rows=read_json(manifest)
    excluded=[r for r in rows if private_thesis_path(r['new'])]
    if not local:
        rows=[r for r in rows if not private_thesis_path(r['new'])]
    rewrites=root/'outputs/archive/maintenance/reference_rewrites.json'
    edited=set(read_json(rewrites)['files']) if local and rewrites.exists() else set()
    frozen=read_json(root/'archive/layout_20261229/frozen_manifest.json')
    if not local:
        frozen=[r for r in frozen if not private_thesis_path(r['file'])]
    snapshots={r['logical_path']:r for r in frozen}
    issues=[]; unchanged=0; updated_text=[]
    for row in rows:
        path=root/row['new']
        if not path.is_file():
            issues.append(dict(file=row['new'],error='missing')); continue
        if digest(path)==row['sha256']:
            unchanged+=1; continue
        if path.suffix not in ('.py','.ps1','.md','.html','.yml'):
            issues.append(dict(file=row['new'],error='scientific artifact changed')); continue
        old=snapshots.get(row['old'])
        if old and digest(root/old['file'])==row['sha256']:
            updated_text.append(dict(file=row['new'],original=old['file']))
        elif row['new'] in edited:
            updated_text.append(dict(file=row['new'],original='local text; recorded path rewrite'))
        else:
            issues.append(dict(file=row['new'],error='unexpected text change'))
    for row in frozen:
        if digest(root/row['file'])!=row['sha256']:
            issues.append(dict(file=row['file'],error='frozen source changed'))
    copies=0
    for name in ['outputs/comparisons/reference/sources.json','outputs/chapters/thesis/current/sources.json']:
        if not (root/name).exists():continue
        for row in read_json(root/name)['files']:
            if digest(root/row['source'])!=row['sha256'] or digest(root/row['file'])!=row['sha256']:
                issues.append(dict(file=row['file'],error='display copy changed'))
            copies+=1
    checked_links=0
    page=root/'outputs/index.html'
    if page.exists():
        parser=Links();parser.feed(page.read_text(encoding='utf-8'))
        for link in parser.links:
            url=urlsplit(link)
            if url.scheme or not url.path:continue
            checked_links+=1
            if not (page.parent/unquote(url.path)).exists():
                issues.append(dict(file=str(page),error='missing link '+link))
    retained=[]
    pending=root/'outputs/archive/maintenance/open_documents_retained.json'
    if pending.exists():
        retained=[r['original'] for r in read_json(pending) if Path(r['original']).exists()]
    allowed=set(OUTPUT_CATEGORIES)|{Path(p).parent.name for p in retained}
    extra=[p.name for p in (root/'outputs').iterdir() if p.is_dir() and p.name not in allowed]
    if extra:issues.append(dict(error='uncategorized output directories',files=extra))
    return dict(status='passed' if not issues else 'failed',files_checked=len(rows),
                private_manifest_entries=len(excluded),
                unchanged_files=unchanged,updated_text=updated_text,frozen_source_files=len(frozen),
                display_copies=copies,navigation_links=checked_links,
                retained_open_originals=retained,issues=issues)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local',action='store_true',help='Also verify private outputs and Word bytes')
    p.add_argument('--output',type=Path)
    a=p.parse_args(); report=verify(repository_root(),a.local)
    if a.output:write_json(a.output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['issues']:raise SystemExit(1)


if __name__=='__main__':main()
