"""One-time mechanical path migration; never rewrites experiment JSON/CSV."""
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit, urlunsplit, unquote
from spectrum_brb.io import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    if (ROOT/'outputs/archive/maintenance/reference_rewrites.json').exists():
        raise FileExistsError('Reference migration already completed')
    plan = read_json(ROOT/'docs/layout_plan.json')['moves']
    mapping = sorted(plan,key=lambda r:len(r[0]),reverse=True)
    moved = read_json(ROOT/'docs/layout_file_manifest.json')
    old_names = {r['new']:r['old'] for r in moved}
    def relocate(relative):
        for old,new in mapping:
            if relative == old or relative.startswith(old+'/'):
                return new+relative[len(old):]
        return relative
    tracked = subprocess.check_output(['git','-c','core.quotepath=false','ls-files','-z'],cwd=ROOT).decode().split('\0')
    candidates = {relocate(p) for p in tracked if p and not p.startswith('archive/')}
    changed = []
    for relative in sorted(candidates):
        path=ROOT/relative
        if not path.is_file() or path.suffix not in ('.py','.md','.html','.yml','.ps1'): continue
        if relative.startswith('outputs/') and path.suffix not in ('.md','.html'): continue
        original = path.read_text(encoding='utf-8-sig')
        text=original
        old_relative=old_names.get(relative,relative)
        if path.suffix in ('.md','.html'):
            def link(value):
                parsed=urlsplit(value)
                if parsed.scheme or not parsed.path or value.startswith('#'): return value
                old_target=Path(os.path.normpath(str(Path(old_relative).parent/unquote(parsed.path)))).as_posix()
                target=relocate(old_target)
                if old_target==target and old_relative==relative: return value
                result=Path(os.path.relpath(ROOT/target,path.parent)).as_posix()
                return urlunsplit(('', '', result, parsed.query, parsed.fragment))
            if path.suffix=='.md':
                text=re.sub(r'(!?\[[^\]]*\]\()([^\s)]+)(\))',lambda m:m[1]+link(m[2])+m[3],text)
            else:
                text=re.sub(r'((?:src|href)=["\'])([^"\']+)(["\'])',lambda m:m[1]+link(m[2])+m[3],text)
        for old,new in mapping:
            if old.startswith('scripts/') and old.endswith('.py'):
                module=new[:-3].replace('/','.')
                text=re.sub(r'(python(?:\.exe)?\s+)'+re.escape(old)+r'(?=[\s`"\'])',lambda m:m[1]+'-m '+module,text)
        for old,new in mapping:
            # Only literal old locations are rewritten; scientific values are untouched.
            text=text.replace(old,new)
        if relative.startswith('scripts/') and path.suffix=='.py':
            text=text.replace('Path(__file__).resolve().parents[1]','Path(__file__).resolve().parents[2]')
            for name in ['run_gap_study','run_gap_sensitivity','run_gap_reliability','report_gap_study']:
                text=text.replace('from '+name+' import ','from scripts.validation.'+name+' import ')
            text=text.replace('from prepare_response_figure import ','from scripts.figures.prepare_response_figure import ')
        if text != original:
            with path.open('w',encoding='utf-8',newline='') as handle:
                handle.write(text)
            changed.append(relative)
    write_json(ROOT/'outputs/archive/maintenance/reference_rewrites.json',dict(files=changed,experiment_records_edited=False))
    print('Rewrote',len(changed),'path-bearing text files; JSON/CSV and scientific graphics untouched')


if __name__=='__main__':main()
