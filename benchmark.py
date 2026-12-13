"""Fixed matched-sample comparators and transport diagnostics. Run after scoring."""
from pathlib import Path
import os, sys
sys.path.insert(0,os.getcwd())
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import KEY, MTC,SFC,config,save,folder
from analysis import fit,scale,GLCM

def glcm(x,roi):
    # Symmetric 3D pooled face neighbors. 32 fixed bins across [-1.5,4.5] whole-image SD.
    lo,hi=np.array(np.where(roi)).min(1),np.array(np.where(roi)).max(1)+1
    box=tuple(slice(a,b) for a,b in zip(lo,hi))
    z=np.clip(np.floor((x[box]+1.5)*32/6),0,31).astype(int)
    m=roi[box]
    h=np.zeros((32,32))
    for a in range(3):
        s=np.moveaxis(m,a,0)
        t=np.moveaxis(z,a,0)
        valid=s[:-1]&s[1:]
        h+=np.bincount(32*t[:-1][valid]+t[1:][valid],minlength=1024).reshape(32,32)
    if h.sum()==0:
        raise ValueError('No within-ROI pairs')
    p=(h+h.T)/(2*h.sum())
    i,j=np.indices(p.shape)
    q=p[p>0]
    return dict(entropy=-(q*np.log2(q)).sum(),contrast=(p*(i-j)**2).sum(),
                autocorrelation=(p*i*j).sum(),cluster_shade=(p*(i+j-2*(p*i).sum())**3).sum())

def augment(c):
    from experiments import scan
    from common import REGIONS
    out=c['output']/'index'
    d=pd.read_csv(out/'joined.csv')
    a=d[(d.roi==MTC)&(d.threshold==.1)&d.eligible]
    x=a[a.layer==6].drop(columns=GLCM,errors='ignore').copy()
    for b in (3,12):
        x=x.merge(a.loc[a.layer==b,KEY+['D']].rename(columns={'D':f'D{b}'}),on=KEY,validate='1:1')
    sf=d[(d.roi==SFC)&(d.threshold==.1)&(d.layer==6)&d.geom_ok]
    x=x.merge(sf[KEY+['D','purity']].rename(columns={'D':'sf','purity':'sf_purity'}),on=KEY,validate='1:1')
    def compute(t):
        v,s,_=scan(folder(c,'index',t))
        return dict(t1_id=t,**glcm(v,np.isin(s,REGIONS[MTC])))
    with ThreadPoolExecutor(max_workers=6) as pool:
        g=pd.DataFrame(pool.map(compute,x.t1_id.tolist()))
    x=x.merge(g,on='t1_id',validate='1:1')
    mv=['volume_mm3','icv_mm3']
    x=x.dropna(subset=mv+GLCM+['D','sf','G','D3','D12','H','age','gap_days','sex','mean_suvr']).copy()
    if not x.subject.is_unique or x.sex.nunique()!=2:
        raise ValueError('Unexpected subject or sex coding')
    x['sex_bin']=pd.Categorical(x.sex).codes
    tr=x[x.split=='train']
    B=np.linalg.lstsq(np.stack([np.ones(len(tr)),tr.sf],1),tr.D,rcond=None)[0]
    x['residual']=x.D-B[0]-B[1]*x.sf
    save(x,out/'bench_private.csv')
    save(pd.DataFrame([dict(slope=B[1],intercept=B[0],mt_purity=x.purity.median(),
                            sf_purity=x.sf_purity.median(),train_r=tr.D.corr(tr.sf))]),out/'controls.csv')
    predict(x,out,c['seed'])

def predict(x,out,seed):
    C=['age','gap_days','sex_bin']
    V=C+['volume_mm3','icv_mm3']
    B=V+GLCM
    models={'demo':C,'vol':V,'glcm':B,'plus_D6':B+['D'],'plus_D3':B+['D3'],
            'plus_D12':B+['D12'],'plus_H6':B+['H'],'plus_SF':B+['sf'],
            'plus_CLS':B+['G'],'plus_residual':B+['residual'],'plus_D6_H6':B+['D','H'],
            'demo_D6':C+['D'],'demo_CLS':C+['G'],'demo_SF':C+['sf'],'demo_residual':C+['residual']}
    tr=x[x.split=='train']
    rows=[]
    for split in ['val','test']:
        te=x[x.split==split]
        assert not set(tr.subject)&set(te.subject)
        y=te.mean_suvr.to_numpy()
        assert len(te)>=20 and np.std(y)>0
        boot=np.random.default_rng(seed).integers(len(te),size=(2000,len(te)))
        sst=((y-y.mean())**2).sum()
        denom=np.var(y[boot],axis=1)*len(y)
        err={}
        for name,cols in models.items():
            mean,sd=tr[cols].mean(),tr[cols].std()
            def matrix(d):
                return np.column_stack([np.ones(len(d)),(d[cols]-mean)/sd])
            coef,_,rank,_=np.linalg.lstsq(matrix(tr),tr.mean_suvr,rcond=None)
            if rank!=len(cols)+1:
                raise ValueError('Rank deficient predictor')
            err[name]=y-matrix(te)@coef
        for name,e in err.items():
            base='demo' if name.startswith('demo') or name=='vol' else ('vol' if name=='glcm' else 'glcm')
            delta=err[base]**2-e**2
            lo,hi=np.quantile(delta[boot].sum(1)/denom,[.025,.975])
            rows.append(dict(split=split,model=name,base=base,n_train=len(tr),n=len(te),
                mae=np.abs(e).mean(),r2=1-e@e/sst,delta=delta.sum()/sst,low=lo,high=hi))
    save(pd.DataFrame(rows),out/'prediction.csv')
    te=x[x.split=='test'].copy()
    extra='volume_mm3 + icv_mm3 + '+' + '.join(GLCM)
    stats=[]
    for name in ['D','H','D3','D12','G','sf','residual']:
        z=scale(tr,te,name)
        for k,v in [('base',''),('adjusted',extra)]:
            stats.append(dict(feature=name,model=k,**fit(z,extra=v)))
    save(pd.DataFrame(stats),out/'slopes.csv')
    proxies=['volume_mm3','icv_mm3','purity','age','G','sf']+GLCM
    save(pd.DataFrame([dict(variable=q,rho=tr.D.corr(tr[q],method='spearman'),n=len(tr)) for q in proxies]),out/'proxies.csv')

if __name__=='__main__':
    augment(config())
