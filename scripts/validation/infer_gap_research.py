"""Explicit opt-in inference using the frozen experimental gap configuration."""
import argparse
import pickle
from pathlib import Path
from spectrum_brb.io import read_json, write_json, digest
from spectrum_brb.inference.support_gaps import GapPoolRuntime


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--study',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Use a new output path')
    run=a.study/'experiment';freeze=read_json(run/'selection_freeze.json');selected=freeze['selected']
    assert freeze['gate_passed']
    assert digest(run/'runs'/str(selected['seed'])/'selected.json')==freeze['selected_file_sha256']
    model=a.root/'models/frozen'
    with (model/'rf.pkl').open('rb') as handle:forest=pickle.load(handle)
    runtime=GapPoolRuntime(forest,read_json(model/'upstream.json'),read_json(model/'selected.json'),
        read_json(a.root/'configs/optimization.json')['x0'],selected['rho'],selected['eta'],
        read_json(run/'full_training_gap_model.json'))
    write_json(a.output,runtime.predict(read_json(a.input),trace=True))


if __name__=='__main__':main()
