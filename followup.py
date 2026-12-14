"""Training-only follow-up. Evaluate the locked SF residual against translation.

The masked scalar projection and nuisance ratios extend the original
full-view projection. No holdout data are used to choose any estimator.
"""
import sys,os
sys.path.insert(0,os.getcwd())
from unittest.mock import patch
import numpy as np
import pandas as pd
from common import config,save
import encoder
from masked import settings,encode
from crossed import report,projection

def ratios(c,name):
    slope=pd.read_csv(c['output']/'index'/'controls.csv').slope.iloc[0]
    x=pd.read_csv(c['output']/'pilot'/'projection.csv')
    x=x[x.layer==6]
    rng=np.random.default_rng(c['seed'])
    def paired(kind,dose):
        d=x[(x.experiment==kind)&(x.dose==dose)].set_index('t1_id').sort_index()
        assert d.index.is_unique and len(d)==30
        return d
    target=paired('target',.20)
    move=paired('shift_1vox',1.)
    noise=paired('noise',.01)
    assert target.index.equals(move.index) and move.index.equals(noise.index)
    def response(g,b):
        return np.abs((g.target_signed-b*g.remote_signed).to_numpy())
    rows=[]
    for label,control in [('shift',move),('noise',noise)]:
        raw=response(control,0)/response(target,0)
        corrected=response(control,slope)/response(target,slope)
        z=corrected/raw
        assert np.isfinite(z).all() and np.all(z>0)
        b=rng.choice(z,(5000,len(z)))
        low,high=np.quantile(np.median(b,axis=1),[.025,.975])
        rows.append(dict(view=name,n=len(raw),condition=label,base=np.median(raw),
            residual=np.median(corrected),ratio=np.median(z),low=low,high=high,lower=int((z<1).sum())))
    return rows

def main():
    c=config()
    alt=settings(c)
    def fixed(model,volume,seed):
        return encode(model,volume,seed,c['seed'])
    with patch.object(encoder,'extract',fixed):
        detail=projection(alt)
    save(report(detail,c['seed'],'score'),alt['output']/'pilot'/'cross_scores.csv')
    summary=pd.DataFrame(ratios(c,'full')+ratios(alt,'masked'))
    save(summary,c['output']/'pilot'/'robustness.csv')
    print(summary.to_string(index=False))

if __name__=='__main__':
    main()
