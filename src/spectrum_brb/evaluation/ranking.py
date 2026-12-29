"""Archived full-ranking metrics; normal rows excluded by the caller."""
import numpy as np
import pandas as pd
from spectrum_brb.optimization.parameters import rankings
from spectrum_brb.inference.taxonomy import MODULE_IDS, ROUTES

def sample_metrics(p,y,rows,local=None):
    ranks=rankings(p);out=[]
    for i,(truth,row) in enumerate(zip(y,rows)):
        order=[int(v) for v in ranks[i] if v>=0];rank=order.index(int(truth))+1 if int(truth) in order else 17
        q=p[i];true=float(q[truth]);conf=float(q.max())
        entry=dict(sample_id=row['sample_id'],truth=MODULE_IDS[truth],module_name=row['module_name'],
          true_state=next(s for s,ids in ROUTES.items() if MODULE_IDS[truth] in ids),
          Top1=rank==1,Top3=rank<=3,MRR=1/rank if rank<=16 else 0.,rank=rank,
          covered=bool(q[truth]>0),no_output=not order,zero_true=true==0,
          NLL=-float(np.log(max(true,1e-15))),Brier=float(np.sum((q-np.eye(16)[truth])**2)),confidence=conf,
          probabilities=q.tolist(),ranking=[MODULE_IDS[j] for j in order])
        if local is not None:
            ids=[MODULE_IDS.index(m) for m in ROUTES[entry['true_state']]]
            within=sorted(ids,key=lambda j:(-local[i,j],j));lr=within.index(int(truth))+1
            entry.update(local_rank=lr,local_failure=lr>3,cross_failure=lr<=3 and rank>3 and q[truth]>0,route_excluded=q[truth]<=0)
        out.append(entry)
    d=pd.DataFrame(out);bins=[]
    for k in range(10):
        mask=(d.confidence>=k/10)&(d.confidence<=(k+1)/10 if k==9 else d.confidence<(k+1)/10)
        bins.append(dict(lower=k/10,upper=(k+1)/10,n=int(mask.sum()),confidence=float(d[mask].confidence.mean()) if mask.any() else None,
                         accuracy=float(d[mask].Top1.mean()) if mask.any() else None))
    summary={k:float(d[k].mean()) for k in ['Top1','Top3','MRR','NLL','Brier']}
    summary.update(n=len(d),Top1_hits=int(d.Top1.sum()),Top3_hits=int(d.Top3.sum()),zero_true=int(d.zero_true.sum()),no_output=int(d.no_output.sum()),
                   ECE10=sum(b['n']/len(d)*abs(b['confidence']-b['accuracy']) for b in bins if b['n']),
                   uncapped_NLL_status='infinite' if d.zero_true.any() else 'finite')
    return summary,out,bins
