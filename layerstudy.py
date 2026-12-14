"""Exploratory layer probes and paired contrasts. No backbone updates or PET tuning."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from common import KEY,REGIONS,LAYERS,manifest,save
from adapt import selected
from associations import FEATURES,ols,inference,bhtab
from statsmodels.stats.multitest import multipletests

TARGETS=['contrast','entropy','wm_gap','volume_mm3','csf']
RATES=np.array([.1,1.,10.,100.])
def ridge(x,y,base,tr,va):
    # Residualize channels and targets against the nuisance-only design on training.
    x=x.astype(float)
    z=x-base@np.linalg.lstsq(base[tr],x[tr],rcond=None)[0]
    b=base@np.linalg.lstsq(base[tr],y[tr],rcond=None)[0]
    e=(y-b)[tr]
    K=z[tr]@z[tr].T
    scale=K.trace()/len(K)
    assert scale>0
    cross=z@z[tr].T
    models=np.stack([b+cross@np.linalg.solve(K+pen*scale*np.eye(len(K)),e) for pen in RATES])
    best=((models[:,va]-y[va])**2).mean(axis=1).argmin(0)
    choices=np.stack([models[i,:,j] for j,i in enumerate(best)],axis=1)
    return b,choices,RATES[best]

def comparison(y,b,p,idx):
    diff=(y-b)**2-(y-p)**2
    v=np.var(y)
    boots=diff[idx].mean(1)/np.var(y[idx],axis=1)
    lo,hi=np.quantile(boots,[.025,.975])
    return dict(n=len(y),base=1-np.mean((y-b)**2)/v,r2=1-np.mean((y-p)**2)/v,
                gain=diff.mean()/v,low=lo,high=hi,p=ttest_1samp(diff,0).pvalue)

def probes(ftp,root,seed):
    rows=[];batch=[]
    with np.load(root/'pooled.npz',allow_pickle=False) as f:
        ids=pd.Index(f['ids'])
        vectors=f['vectors']
        assert ids.is_unique and vectors.shape==(len(ids),3,7,768)
    ftp=ftp[ftp.layer==6].copy()
    for i,roi in enumerate(REGIONS):
        x=ftp[(ftp.roi==roi)&ftp.geom_ok].dropna(subset=TARGETS).copy()
        assert x.subject.is_unique
        order=ids.get_indexer(x.t1_id)
        assert min(order)>=0
        tr,va,te=[(x.split==s).to_numpy() for s in ('train','val','test')]
        assert min(tr.sum(),va.sum(),te.sum())>20
        y=x[TARGETS].to_numpy(float)
        base=np.column_stack([np.ones(len(x)),x.age,x.sex.str.upper().str.startswith('F'),x.icv_mm3/1e6]).astype(float)
        preds={}
        for kind,ii in [('regional',i),('whole',6)]:
            for j,l in enumerate(LAYERS):
                b,z,pen=ridge(vectors[order,j,ii,:],y,base,tr,va)
                preds[kind,l]=z
                for m,target in enumerate(TARGETS):
                    batch.append(pd.DataFrame(dict(t1_id=x.t1_id,split=x.split,roi=roi,target=target,model=kind,
                            layer=l,true=y[:,m],baseline=b[:,m],prediction=z[:,m],penalty=pen[m])))
        idx=np.random.default_rng(seed).integers(te.sum(),size=(3000,te.sum()))
        for m,target in enumerate(TARGETS):
            def compare(family,l,other,first,second):
                stat=comparison(y[te,m],second[te,m],first[te,m],idx)
                rows.append(dict(roi=roi,target=target,layer=l,second=other,family=family,
                             ntrain=tr.sum(),nval=va.sum(),**stat))
            for l in LAYERS:
                r=preds['regional',l];w=preds['whole',l]
                compare('above_covariates',l,0,r,b)
                compare('above_whole',l,l,r,w)
            for a,b2 in combinations(LAYERS,2):
                compare('paired_depth',a,b2,preds['regional',a],preds['regional',b2])
    save(bhtab(rows,['family']),root/'probe.csv')
    save(pd.concat(batch),root/'probe_predictions_private.csv')
    print('FINISHED probes',len(rows),flush=True)

def residuals(g,fields):
    x=np.column_stack([np.ones(len(g)),g.age,g.sex.str.upper().str.startswith('F'),g.icv_mm3/1e6]).astype(float)
    y=g[fields].to_numpy(float)
    r=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    return r/np.linalg.norm(r,axis=0)

def compare_slopes(arm,x,ref):
    paired=[];mapping=[];full=[]
    for roi in REGIONS:
        def common(d):
            a=d[(d.roi==roi)&d.eligible].dropna(subset=TARGETS+list(FEATURES))
            keep=a.groupby('subject').size()
            a=a[a.subject.isin(keep[keep==3].index)].sort_values(['layer','subject'])
            assert a.subject.nunique()>30 and not a.duplicated(['subject','layer']).any()
            return {l:z.reset_index(drop=True) for l,z in a.groupby('layer')}
        group,train=common(x),common(ref)
        fits={}
        for l in LAYERS:
            a=group[l];r=train[l]
            assert a.subject.equals(group[3].subject)
            res=residuals(a,list(FEATURES)+TARGETS)
            mat=res[:,:3].T@res[:,3:]
            for i,k in enumerate(FEATURES):
                base,u=ols(a,k,r)
                fits[l,k]=(base['beta'],u)
                extended=ols(a,k,r,TARGETS+['icv_mm3'])[0]
                keys=dict(arm=arm,roi=roi,feature=k,layer=l)
                full.append(dict(**keys,original=base['beta'],original_r=base['partial'],**extended))
                for j,v in enumerate(TARGETS):
                    mapping.append(dict(**keys,target=v,n=len(a),partial=mat[i,j]))
        def contrast(family,l,k,l2,k2):
            b,u=fits[l,k];d,v=fits[l2,k2]
            paired.append(dict(arm=arm,roi=roi,family=family,layer=l,feature=k,layer2=l2,feature2=k2,
                    slope1=b,slope2=d,**inference(b-d,u-v,5)))
        for l in LAYERS:
            for a,b in combinations(FEATURES,2):contrast('descriptor',l,a,l,b)
        for k in FEATURES:
            for a,b in combinations(LAYERS,2):contrast('depth',a,k,b,k)
    return paired,mapping,full

def joint(c,root,ftp):
    amy=pd.read_csv(c['output']/'abeta/joined.csv')
    amy=amy[(amy.threshold==.10)&~amy.subject.isin(manifest(c,'all').subject)]
    phen=pd.read_csv(root/'amy_measurements.csv')
    amy=amy.drop(columns=['wm_gap','csf','contrast','entropy','cluster_shade','autocorrelation'],errors='ignore').merge(
          phen,on=['t1_id','roi'],validate='many_to_one',how='left',indicator='tissue_match')
    assert amy.tissue_match.eq('both').all()
    ft=ftp[ftp.split=='train']
    paired=[];mapping=[];full=[]
    for arm,a,r in [('FTP_train',ft,ft),('FTP_test',ftp[ftp.split=='test'],ft)]+[
            (tracer+'_separate',part,part) for tracer,part in amy.groupby('tracer')]:
        p,m,f=compare_slopes(arm,a,r)
        paired.extend(p);mapping.extend(m);full.extend(f)
    z=bhtab(paired,['family','arm'])
    for family in ['descriptor','depth']:
        use=(z.family==family)&(z.arm!='FTP_test')
        assert use.sum()==162
        z.loc[use,'q162']=multipletests(z.loc[use,'p'],method='fdr_bh')[1]
    save(z,root/'pair.csv')
    save(pd.DataFrame(mapping),root/'phenotype.csv')
    save(bhtab(full,['arm']),root/'adjusted.csv')
    print('FINISHED joint',len(z),flush=True)

if __name__=='__main__':
    c=selected()
    root=c['output']/'layers'
    ftp=pd.read_csv(c['output']/'index/challenge_private.csv')
    assert ftp.threshold.eq(.10).all()
    probes(ftp,root,c['seed'])
    joint(c,root,ftp)
