"""Leave-one-reference-out gap persistence; training diagnostics, no search."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum_brb.io import read_json,write_json
from spectrum_brb.inference.support_gaps import select_gaps


def diagnose(root,out):
    out.mkdir(parents=True,exist_ok=False)
    features=pd.read_csv(root/'data/training/features.csv',float_precision='round_trip').set_index('sample_id')
    frame=pd.read_csv(root/'data/training/manifest.csv').set_index('sample_id').join(features,validate='one_to_one')
    records=[]
    for partition in read_json(root/'data/training_oof/isolation.json'):
        f=partition['fold'];training=frame.loc[partition['fit_ids']]
        assert set(training.split)=={'train'}
        model=read_json(root/f'models/training_folds/fold{f}/upstream.json')['module_model']
        gaps=read_json(root/f'results/support_gap_study_20261229/preflight_roundtrip/fold{f}_gaps.json')
        for mid,profile in model['profiles'].items():
            subset=training[training.fault_module_id.isin(profile['pooled_ids'])]
            for feature,ref in profile['references'].items():
                g=gaps['profiles'][mid][feature];values=subset[feature].to_numpy(float)
                if not g['gaps']:continue
                replicas=[select_gaps(np.delete(values,i),ref['low'],ref['high'],g['scale']) for i in range(len(values))]
                for a,b in g['gaps']:
                    center=(a+b)/2
                    persistence=float(np.mean([any(low<center<high for low,high in candidate) for candidate in replicas]))
                    records.append(dict(fold=f,module=mid,feature=feature,low=a,high=b,n=len(values),
                                        deletion_persistence=persistence))
    table=pd.DataFrame(records);table.to_csv(out/'gap_persistence.csv',index=False)
    result=dict(training_only=True,development_read=False,new_searches=0,n=len(table),
                stable=int((table.deletion_persistence==1).sum()),
                unstable=int((table.deletion_persistence<1).sum()),
                minimum=float(table.deletion_persistence.min()),mean=float(table.deletion_persistence.mean()),
                note='One-reference deletion sensitivity with frozen endpoints and scales; not a probability of correctness')
    write_json(out/'analysis.json',result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();diagnose(a.root,a.out)
