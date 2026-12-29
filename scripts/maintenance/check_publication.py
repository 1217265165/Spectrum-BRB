"""Reject thesis documents and editing templates in the index or reachable history."""
import argparse
import json
from pathlib import Path
import subprocess
from scripts.maintenance.publication_policy import private_thesis_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    if args.history:
        raw=subprocess.check_output(['git','log','--all','--format=','--name-only','-z'],cwd=root)
        names=set(x.strip('\n') for x in raw.decode('utf-8').split('\0') if x.strip('\n'))
    else:
        names=set(subprocess.check_output(['git','ls-files','-z'],cwd=root).decode('utf-8').split('\0'))-{''}
    blocked=sorted(p for p in names if private_thesis_path(p))
    print(json.dumps(dict(scope='reachable_history' if args.history else 'index',
                         paths_checked=len(names),private_files=blocked,
                         status='failed' if blocked else 'passed'),ensure_ascii=False,indent=2))
    if blocked:raise SystemExit(1)


if __name__=='__main__':main()
