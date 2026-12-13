"""Paired held-out performance and Holm family for the two frozen mask settings."""
import sys,os
sys.path.insert(0,os.getcwd())
import numpy as np
import pandas as pd
from common import KEY,config,save
from analysis import GLCM
from statsmodels.stats.multitest import multipletests

def compare(c):
    root=c['output']
    a=root/'index'
    b=root/'mask75'/'index'
    x=pd.read_csv(a/'bench_private.csv')
    y=pd.read_csv(b/'bench_private.csv')
    assert set(x.subject)==set(y.subject)
    d=x.merge(y[KEY+['D','split','mean_suvr']],on=KEY+['split','mean_suvr'],validate='one_to_one',suffixes=('_full','_masked'))
    assert len(d)==len(x)==len(y)
    col=['age','gap_days','sex_bin','volume_mm3','icv_mm3']+GLCM
    tr=d[d.split=='train']
    rows=[]
    for split in ['val','test']:
        te=d[d.split==split]
        obs=te.mean_suvr.to_numpy()
        err=[]
        for f in ['D_full','D_masked']:
            use=col+[f]
            def design(p):
                return np.column_stack((np.ones(len(p)),(p[use]-tr[use].mean())/tr[use].std()))
            coef=np.linalg.lstsq(design(tr),tr.mean_suvr,rcond=None)[0]
            err.append((obs-design(te)@coef)**2)
        change=err[0]-err[1]
        idx=np.random.default_rng(c['seed']).integers(len(te),size=(2000,len(te)))
        lo,hi=np.quantile(change[idx].mean(1)/np.var(obs[idx],axis=1),[.025,.975])
        rows.append(dict(split=split,n=len(te),paired_r=te.D_full.corr(te.D_masked),
                        masked_minus_full_r2=change.mean()/obs.var(),low=lo,high=hi))
    save(pd.DataFrame(rows),b/'difference.csv')
    tests=pd.concat([pd.read_csv(folder/'primary.csv').query("model=='primary'").assign(mask_pct=m)
                     for folder,m in [(a,0),(b,75)]])
    assert len(tests)==2 and tests.status.eq('ok').all()
    tests['p_holm']=multipletests(tests.p,method='holm')[1]
    save(tests,b/'family.csv')

if __name__=='__main__':
    compare(config())
