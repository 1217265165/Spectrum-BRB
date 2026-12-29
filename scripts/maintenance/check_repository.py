"""Check tracked release files, scientific assets, and publication boundaries."""
import ast
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit
from spectrum_brb.layout import verify_archived_hash
from scripts.maintenance.publication_policy import private_thesis_path

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values=[]
    def handle_starttag(self,tag,attrs):
        self.values.extend(v for k,v in attrs if k in ['src','href'] and v)


def main():
    names=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode('utf-8').split('\0')
    paths=[ROOT/n for n in sorted(set(names)) if n]
    issues=[]
    links_checked=0
    for path in paths:
        relative=path.relative_to(ROOT).as_posix()
        if private_thesis_path(relative):
            issues.append([relative,'thesis content must remain local'])
        if path.stat().st_size>50*1024**2:
            issues.append([relative,'file exceeds 50 MiB'])
        if (path.suffix.lower() in {'.docx','.pem','.key'} or any(x in relative.lower() for x in
            ['codex_history','rollout-','.env','features_test','test_manifest','formal_curves.npz','.sqlite'])):
            issues.append([relative,'private or sealed file name'])
        if path.suffix in {'.py','.md','.json','.toml','.yml','.html'}:
            text=path.read_text(encoding='utf-8-sig')
            for signature in [r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',r'sk-[A-Za-z0-9_-]{40,}']:
                if re.search(signature,text):issues.append([relative,'credential-like content'])
            if path.suffix=='.py':ast.parse(text,filename=relative)
            if path.suffix in {'.md','.html'} and not relative.startswith('archive/layout_20261229/frozen/'):
                parser=Links()
                if path.suffix=='.html':
                    parser.feed(text)
                    links=parser.values
                else:links=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text)
                for value in links:
                    value=value.split(' "',1)[0].strip('<>')
                    parsed=urlsplit(value)
                    if parsed.scheme or not parsed.path or value.startswith('#'):continue
                    target=(path.parent/unquote(parsed.path)).resolve()
                    links_checked+=1
                    if target.is_relative_to(ROOT) and private_thesis_path(target.relative_to(ROOT)):
                        issues.append([relative,'public link to local-only thesis file: '+value])
                    if not target.exists():issues.append([relative,'missing link: '+value])
    manifest=json.loads((ROOT/'docs/source_manifest.json').read_text(encoding='utf-8'))
    for entry in manifest:
        if private_thesis_path(entry['destination']):
            continue
        try:
            verify_archived_hash(ROOT,entry['destination'],entry['published_sha256'])
        except ValueError:
            issues.append([entry['destination'],'publication hash mismatch'])
    report=dict(files=len(paths),bytes=sum(p.stat().st_size for p in paths),
                local_links_checked=links_checked,source_manifest_entries=len(manifest),
                issues=issues,status='passed' if not issues else 'failed')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if issues:raise SystemExit(1)


if __name__=='__main__':main()
