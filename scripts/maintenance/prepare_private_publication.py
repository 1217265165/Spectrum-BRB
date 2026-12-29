"""Back up private manuscript files and untrack them without deleting local files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from scripts.maintenance.publication_policy import private_thesis_path


def git(root,*args):
    return subprocess.check_output(['git',*args],cwd=root)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root,backup):
    if backup==root or root in backup.parents:
        raise ValueError('Privacy backup must be outside the public repository')
    backup.mkdir(parents=True,exist_ok=False)
    git(root,'bundle','create',str(backup/'original-history.bundle'),'--all')
    indexed=[n for n in git(root,'ls-files','-z').decode('utf-8').split('\0') if n]
    current=sorted(p for p in indexed if private_thesis_path(p))
    historical={n.strip('\n') for n in git(root,'log','--all','--format=','--name-only','-z').decode('utf-8').split('\0') if n.strip('\n')}
    removed=sorted(p for p in historical if private_thesis_path(p))
    files=[]
    for name in current:
        source=root/name; target=backup/'local_files'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        expected=sha(source)
        if sha(target)!=expected:raise ValueError('Backup mismatch: '+name)
        files.append(dict(path=name,sha256=expected))
    manifest=dict(original_head=git(root,'rev-parse','HEAD').decode().strip(),
                  remote_refs=git(root,'ls-remote','origin').decode(),
                  local_files=files,history_paths=removed)
    (backup/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (backup/'private_paths.txt').write_text('\n'.join(removed)+'\n',encoding='utf-8')
    for name in current:
        subprocess.run(['git','rm','--cached','--',name],cwd=root,check=True,stdout=subprocess.DEVNULL)
    for row in files:
        if sha(root/row['path'])!=row['sha256']:raise ValueError('Local file changed')
    print(json.dumps(dict(backup=str(backup),untracked_files=len(current),
                         historical_paths=len(removed),local_files_preserved=True),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backup',type=Path,required=True)
    a=p.parse_args()
    prepare(Path(__file__).resolve().parents[2],a.backup.resolve())
