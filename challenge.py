"""Assess regional anatomy, co-occurrence features, prediction and nuisance sensitivity."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr
from common import REGIONS,KEY,LAYERS,MTC,SFC,folder,save,manifest
from adapt import selected
from associations import FEATURES,ols,bhtab
from analysis import GLCM
from benchmark import glcm
from experiments import scan

def anatomy(c):
    out=c['output']
    data=pd.read_csv(out/'index'/'joined.csv')
    data=data[data.threshold==.10].copy()
    def describe(t):
        x,s,_=scan(folder(c,'index',t))
        rows=[]
        for roi,pair in REGIONS.items():
            m=np.isin(s,pair)
            edge=binary_dilation(m,iterations=3)&~m
            wm=edge&np.isin(s,[2,41])
            fluid=edge&np.isin(s,[4,5,14,15,24,43,44])
            rows.append(dict(t1_id=t,roi=roi,wm_gap=x[wm].mean()-x[m].mean() if wm.sum()>10 else np.nan,
                             csf=fluid.sum()/max(1,edge.sum()),**glcm(x,m)))
        return rows
    with ThreadPoolExecutor(6) as pool:
        features=pd.DataFrame([row for rows in pool.map(describe,data.t1_id.unique()) for row in rows])
    data=data.drop(columns=GLCM,errors='ignore').merge(features,on=['roi','t1_id'],validate='many_to_one')
    save(data,out/'index'/'challenge_private.csv')
    cor=[]
    for (roi,layer),part in data[(data.split=='train')&data.geom_ok].groupby(['roi','layer']):
        for k in FEATURES:
            for other in ['volume_mm3','icv_mm3','wm_gap','csf','purity','age','G',*GLCM]:
                z=part[[k,other]].dropna()
                rho,p=spearmanr(z[k],z[other])
                cor.append(dict(roi=roi,layer=layer,feature=k,variable=other,n=len(z),rho=rho,p=p,family='all'))
    save(bhtab(cor,['family']),out/'summary/anatomy.csv')
    rows=[]
    for (split,roi,l),g in data.groupby(['split','roi','layer']):
        a=g[g.eligible]
        assert a.subject.is_unique and len(a)>20
        z=a[list(FEATURES)].corr(method='spearman')
        rows.append(dict(split=split,roi=roi,layer=l,total=len(g),geom=g.geom_ok.sum(),
                    n=len(a),nJ=a.J.count(),nc=(a.diagnosis=='NC').sum(),female=a.sex.str.upper().str.startswith('F').sum(),
                    age=a.age.mean(),sd_age=a.age.std(),gap=a.gap_days.median(),purity=a.purity.median(),
                    dh=z.loc['D','H'],dj=z.loc['D','J'],hj=z.loc['H','J'],
                    **{f+'_mean':a[f].mean() for f in FEATURES},**{f+'_sd':a[f].std() for f in FEATURES}))
    save(pd.DataFrame(rows),out/'summary/qc.csv')
    return data

def incremental(c,data):
    out=c['output']/'summary'
    predictions=[]
    C=['age','female','gap_days'];V=C+['volume_mm3','icv_mm3'];B=V+GLCM
    for roi in REGIONS:
        a=data[(data.roi==roi)&data.eligible].copy()
        d=a[a.layer==6].copy()
        d['female']=d.sex.str.upper().str.startswith('F').astype(float)
        for l in LAYERS:
            part=a[a.layer==l]
            d=d.merge(part[KEY+list(FEATURES)].rename(columns={k:f'{k}{l}' for k in FEATURES}),on=KEY,validate='one_to_one')
        models={'C':C,'V':V,'B':B,'G':B+['G']}
        for l in LAYERS:
            fs=[f'{k}{l}' for k in FEATURES]
            for k in fs:models[k]=B+[k]
            models[f'DHJ{l}']=B+fs
        allcols=[f'{k}{l}' for k in FEATURES for l in LAYERS]
        models['all9']=B+allcols
        models['global9']=B+['G']+allcols
        d=d.dropna(subset=models['global9']+['mean_suvr'])
        tr=d[d.split=='train']
        for split in ('val','test'):
            e=d[d.split==split]
            assert len(e)>20 and len(tr)>100
            y=e.mean_suvr.to_numpy()
            rng=np.random.default_rng(c['seed'])
            idx=rng.integers(len(e),size=(2000,len(e)))
            vy=y.var()
            den=y[idx].var(1)
            errors={}
            for label,cols in models.items():
                mu=tr[cols].mean()
                sd=tr[cols].std()
                def mat(d):
                    return np.column_stack([np.ones(len(d)),(d[cols]-mu)/sd])
                X=mat(tr)
                assert np.linalg.matrix_rank(X)==X.shape[1]
                coef=np.linalg.lstsq(X,tr.mean_suvr,rcond=None)[0]
                errors[label]=y-mat(e)@coef
            for label,err in errors.items():
                base={'C':'C','V':'C','B':'V','global9':'G'}.get(label,'B')
                diff=errors[base]**2-err**2
                low,high=np.quantile(diff[idx].mean(1)/den,[.025,.975])
                predictions.append(dict(roi=roi,split=split,model=label,base=base,n_train=len(tr),n=len(e),
                    mae=np.abs(err).mean(),r2=1-(err**2).mean()/vy,delta=diff.mean()/vy,low=low,high=high))
    save(pd.DataFrame(predictions),out/'prediction.csv')

def sensitivity(c):
    a=pd.read_csv(c['output']/'index/joined.csv')
    x=a[(a.roi==MTC)&a.eligible&(a.layer==6)]
    rows=[]
    for q,g in x.groupby('threshold'):
        for k in FEATURES:
            ref=g[(g.split=='train')&g[k].notna()]
            e=g[(g.split=='test')&g[k].notna()]
            for name,s in [('usable',e),('complete',e[e.pet_coverage==1])]:
                rows.append(dict(feature=k,threshold=q,subset=name,**ols(s,k,ref)[0]))
    save(pd.DataFrame(rows),c['output']/'summary/sensitivity.csv')

def spatial(c):
    # Reduce private arrays to pooled means. No exported region/stratum has fewer than 20 scans per patch.
    d=pd.read_csv(c['output']/'index/joined.csv')
    x=d[(d.threshold==.10)&(d.layer==6)&(d.roi==MTC)&d.eligible&(d.split=='train')].copy()
    design=np.column_stack([np.ones(len(x)),x.age,x.sex.str.upper().str.startswith('F'),x.gap_days]).astype(float)
    x['residual']=x.mean_suvr-design@np.linalg.lstsq(design,x.mean_suvr,rcond=None)[0]
    x=x.sort_values('residual')
    n=len(x)//4
    def pool(t):
        z=np.load(c['output']/'index/maps'/(t+'.npy'))
        s=scan(folder(c,'index',t))[1]
        def occupancy(m):
            return m.reshape(16,8,16,8,16,8).mean((1,3,5))
        return z,occupancy(s>0),occupancy(np.isin(s,REGIONS[MTC]))
    groups=[]
    for grp in (x.head(n),x.tail(n)):
        with ThreadPoolExecutor(6) as workers:
            values=list(workers.map(pool,grp.t1_id))
        z,w,m=[np.stack(t) for t in zip(*values)]
        groups.append((z.mean(0),w.mean(0),m.mean(0)))
    assert n>=20
    lo,hi=groups
    keep=np.minimum(lo[1],hi[1])>=.5
    rows=[]
    for i,l in enumerate(LAYERS):
        for a,b,k in zip(*np.where(keep)):
            rows.append(dict(layer=l,x=a,y=b,z=k,group_n=n,mt=(lo[2][a,b,k]+hi[2][a,b,k])/2,
                        low=lo[0][i,a,b,k],high=hi[0][i,a,b,k],delta=hi[0][i,a,b,k]-lo[0][i,a,b,k]))
    save(pd.DataFrame(rows),c['output']/'summary/spatial.csv')

if __name__=='__main__':
    c=selected()
    data=anatomy(c)
    print('FINISHED anatomy',flush=True)
    incremental(c,data)
    sensitivity(c)
    spatial(c)
    print('FINISHED challenge',flush=True)
