"""Existing literature-inspired adapters, separated from the main method."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from spectrum_brb.io import write_json
from spectrum_brb.comparisons.hcf import HCFAdapter
from spectrum_brb.comparisons.brb_p import BRBPAdapter
from spectrum_brb.comparisons.brb_mu import BRBMUAdapter
from spectrum_brb.comparisons.dbrb import DBRBAdapter
from spectrum_brb.comparisons.a_ibrb import AIBRBAdapter


def compare(data_path,output):
    with np.load(data_path,allow_pickle=False) as z:
        x,y,xe,ye=[z[k] for k in ['X_train','y_train','X_evaluation','y_evaluation']]
    if x.ndim!=2 or xe.ndim!=2 or x.shape[1]!=xe.shape[1]:
        raise ValueError('Expected equal feature dimensions')
    if not np.isfinite(x).all() or not np.isfinite(xe).all():
        raise ValueError('Nonfinite features')
    classes=np.unique(y)
    if not np.array_equal(classes,np.arange(len(classes))) or not set(ye)<=set(classes):
        raise ValueError('Use consecutive integer labels, starting at zero')
    rows=[]
    for cls in [HCFAdapter,BRBPAdapter,BRBMUAdapter,DBRBAdapter,AIBRBAdapter]:
        model=cls()
        model.fit(x,y,meta={'feature_names':[f'X{i+1}' for i in range(x.shape[1])]})
        result=model.predict(xe)
        predicted=result['system_pred']
        rows.append(dict(method=model.name,accuracy_percent=100*accuracy_score(ye,predicted),
                         macro_f1_percent=100*f1_score(ye,predicted,average='macro',zero_division=0)))
    write_json(output,dict(scope='explicit user-supplied matrices',results=rows,
        note='Original project approximations; this generic adapter runner is not a replay of archived thesis comparisons.'))

