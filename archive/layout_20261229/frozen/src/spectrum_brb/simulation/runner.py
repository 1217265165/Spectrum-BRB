"""Explicit training-only generation using the frozen formal simulation kernel."""
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json,write_json,write_jsonl,digest
from spectrum_brb.simulation.kernels import context
from spectrum_brb.simulation.generation import check_routes,sample,SEVERITIES


def generate_training(baseline,protocol,output):
    cfg=read_json(protocol)
    check_routes(cfg)
    with np.load(baseline,allow_pickle=False) as z:
        base={k:z[k] for k in z.files}
    c=context(base)
    if base['traces'].shape!=(64,len(c['f'])):
        raise ValueError('The archived protocol requires 64 healthy baseline curves')
    residuals=base['traces']-np.median(base['traces']-c['r'],axis=1)[:,None]-c['r']
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'protocol.json',dict(source=cfg,baseline_sha256=digest(baseline),split='train'))
    slots=[(m,s,r) for m in cfg['modules'] for s in SEVERITIES
           for r in range(1,cfg['per_module_severity_quota']['train']+1)]
    slots += [(None,'normal',r) for r in range(1,cfg['normal_quota']['train']+1)]
    records,curves,manifest=[],[],[]
    for m,severity,replicate in slots:
        mid=m['fault_module_id'] if m else ''
        sid=f'TRAIN_{mid or "NORMAL"}_{severity}_{replicate:03d}'
        for attempt in range(1,cfg['max_attempts']+1):
            _,_,final,record,reasons=sample(m,c,residuals,cfg,'train',severity,replicate,attempt)
            if not reasons:
                break
        else:
            raise RuntimeError('Simulation quota could not be filled: '+sid)
        records.append(dict(sample_id=sid,**record))
        curves.append(final)
        manifest.append(dict(sample_id=sid,split='train',fault_module_id=mid,
            system_state=m['system_state'] if m else 'normal',module_name=m['module_name'] if m else 'normal',severity=severity))
    np.savez_compressed(output/'training_curves.npz',frequency=c['f'],curves=np.array(curves))
    pd.DataFrame(manifest).to_csv(output/'training_manifest.csv',index=False,encoding='utf-8-sig')
    write_jsonl(output/'generation_records.jsonl',records)
