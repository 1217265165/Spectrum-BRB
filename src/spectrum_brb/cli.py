"""Explicit entry points: inference, cached training, archived results, simulation."""
import argparse
import json
from pathlib import Path
from spectrum_brb.io import read_json, read_jsonl, write_json, write_jsonl, digest, load_training_cache
from spectrum_brb.layout import repository_root, default_output, OUTPUT_CATEGORIES


def main(argv=None):
    root=repository_root()
    parser=argparse.ArgumentParser(prog='spectrum-brb')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('infer',help='Run the full frozen feature-to-ranking entry point')
    p.add_argument('--model',type=Path,default=root/'models/frozen')
    p.add_argument('--parameters',type=Path,default=root/'configs/inference_initial.json')
    p.add_argument('--input',type=Path,required=True,help='JSON object of observed features')
    p.add_argument('--output',type=Path,help='Optional; defaults to outputs/validation/inference/<run>/prediction.json')
    p=sub.add_parser('optimize',help='Explicitly start the archived training-only P-CMA-ES protocol')
    p.add_argument('--cache',type=Path,default=root/'data/training_oof')
    p.add_argument('--config',type=Path,default=root/'configs/optimization.json')
    p.add_argument('--mode',choices=['pool','joint'],required=True)
    p.add_argument('--output',type=Path)
    p=sub.add_parser('verify',help='Recompute metrics and selected objectives without searching')
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--output',type=Path)
    p=sub.add_parser('plot',help='Reproduce the archived generation-mean training figure')
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--output',type=Path)
    p=sub.add_parser('paper-figures',help='Paper-size figures 2-11, 4-6 and 4-7 from archived data only')
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--figure',choices=['all','2-11','4-6','4-7'],default='all')
    p.add_argument('--output',type=Path)
    p=sub.add_parser('simulate',help='Generate one explicit training simulation split from a local healthy baseline')
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--protocol',type=Path,default=root/'configs/simulation_source.json')
    p.add_argument('--output',type=Path)
    p=sub.add_parser('compare',help='Evaluate the five existing comparison adapters on supplied matrices')
    p.add_argument('--data',type=Path,required=True,help='NPZ: X_train,y_train,X_evaluation,y_evaluation')
    p.add_argument('--output',type=Path)
    for chapter in ['chapter2','chapter3']:
        p=sub.add_parser(chapter,help='Independently verify or redraw archived chapter evidence')
        p.add_argument('--action',choices=['verify','plot'],required=True)
        p.add_argument('--root',type=Path,default=root)
        p.add_argument('--figure',default='all')
        p.add_argument('--baseline',type=Path,help='Private healthy baseline, required only for chapter2 healthy plot')
        p.add_argument('--output',type=Path)
    p=sub.add_parser('supplement',help='Recompute paired outcomes, matched routing and seed summaries without searching')
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--output',type=Path)
    sub.add_parser('paths',help='Show the five output categories and project root')
    args=parser.parse_args(argv)
    if args.command=='paths':
        print(json.dumps(dict(root=str(root),outputs={k:str(root/'outputs'/k) for k in OUTPUT_CATEGORIES}),indent=2))
        return
    if args.output is None:
        args.output=default_output(getattr(args,'root',root),args.command,getattr(args,'action',None),getattr(args,'figure',None))
    args.output=args.output.resolve()
    if args.output.exists():
        raise FileExistsError('Use a new output location: '+str(args.output))
    if args.command=='infer':
        import pickle
        from spectrum_brb.inference.pooling import PowerPoolRuntime
        model=args.model
        # Only use a trusted project-owned pickle; arbitrary pickles execute code.
        with (model/'rf.pkl').open('rb') as handle:
            forest=pickle.load(handle)
        pars=read_json(args.parameters)
        runtime=PowerPoolRuntime(forest,read_json(model/'upstream.json'),read_json(model/'selected.json'),pars['theta'],pars['rho'])
        write_json(args.output,runtime.predict(read_json(args.input),trace=True))
    elif args.command=='optimize':
        from spectrum_brb.optimization.pcmaes import search
        inputs={str(p):digest(p) for p in [args.config,*[args.cache/n for n in ['cache.npz','rows.jsonl','temperatures.json']]]}
        search(load_training_cache(args.cache),read_json(args.config),args.mode,args.output,inputs)
    elif args.command=='verify':
        from spectrum_brb.evaluation.verify import verify
        result=verify(args.root.resolve())
        write_json(args.output,result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    elif args.command=='plot':
        from spectrum_brb.visualization.training import render
        render(args.root.resolve(),args.output.resolve())
    elif args.command=='paper-figures':
        from spectrum_brb.visualization.paper_revision import render
        render(args.root.resolve(),args.output.resolve(),args.figure)
    elif args.command=='simulate':
        from spectrum_brb.simulation.runner import generate_training
        generate_training(args.baseline,args.protocol,args.output)
    elif args.command in ['chapter2','chapter3']:
        if args.output.exists():raise FileExistsError(args.output)
        if args.action=='plot':
            from spectrum_brb.visualization.chapters import render_chapter
            render_chapter(args.root.resolve(),args.output.resolve(),args.command,args.figure,args.baseline)
        else:
            from spectrum_brb.evaluation.chapters import verify_chapter2,verify_chapter3
            print(json.dumps((verify_chapter2 if args.command=='chapter2' else verify_chapter3)(args.root.resolve(),args.output.resolve()),ensure_ascii=False))
    elif args.command=='supplement':
        from spectrum_brb.evaluation.chapters import supplemental
        print(json.dumps(supplemental(args.root.resolve(),args.output.resolve()),ensure_ascii=False))
    else:
        from spectrum_brb.comparisons.runner import compare
        compare(args.data,args.output)
    print('Output: '+str(args.output))


if __name__=='__main__':main()
