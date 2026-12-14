"""A fixed grid of local, global and within-participant regressions."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
from common import REGIONS,LAYERS,MTC,SFC,KEY,manifest,save
from analysis import joined,fit
from adapt import selected

FEATURES=('D','H','J')

def bhtab(rows,groups):
    x=pd.DataFrame(rows)
    x['q']=np.nan
    for _,a in x.groupby(groups):
        x.loc[a.index,'q']=multipletests(a.p.fillna(1),method='fdr_bh')[1]
    return x

def ols(df,key,reference,extra=(),outcome='mean_suvr'):
    cols=[key,*extra]
    s=df[cols].astype(float)
    s=(s-reference[cols].mean())/reference[cols].std()
    age=df.age.to_numpy(float)
    X=np.column_stack([np.ones(len(s)),s,age-age.mean(),df.sex.str.upper().str.startswith('F').astype(float),df.gap_days])
    y=df[outcome].to_numpy(float)
    assert np.isfinite(X).all() and np.isfinite(y).all()
    assert np.linalg.matrix_rank(X)==X.shape[1] and len(X)>X.shape[1]+5
    P=np.linalg.pinv(X)
    b=P@y
    residual=y-X@b
    leverage=(X*P.T).sum(axis=1)
    assert (leverage<1-1e-8).all()
    influence=P[1]*residual/(1-leverage)
    rem=np.delete(X,1,axis=1)
    M=np.column_stack([X[:,1],y])
    Z=M-rem@np.linalg.lstsq(rem,M,rcond=None)[0]
    rho=np.corrcoef(Z.T)[0,1]
    return dict(**inference(b[1],influence,X.shape[1]),partial=rho,
        scale=reference[key].std(),mean=reference[key].mean()),influence

def inference(beta,u,p):
    n=len(u)
    se=np.sqrt(u@u)
    half=t.ppf(.975,n-p)*se
    return dict(n=n,beta=beta,se=se,low=beta-half,high=beta+half,p=2*t.sf(abs(beta/se),n-p))

def cohorts(c,ftp,amy):
    subjects=set(manifest(c,'all').subject)
    train=ftp[ftp.split=='train']
    yield 'FTP_train',train,train
    yield 'FTP_test',ftp[ftp.split=='test'],train
    for tracer in ('AV45','FBB'):
        a=amy[amy.tracer==tracer]
        sub=a[~a.subject.isin(subjects)]
        yield tracer+'_separate',sub,sub
        yield tracer+'_all',a,a

def grid(c,ftp,amy):
    raw=[];adjusted=[];pair=[];counts=[];specific=[]
    for arm,df,ref in cohorts(c,ftp,amy):
        for roi in REGIONS:
            def at(d,layer):
                return d[(d.roi==roi)&(d.layer==layer)&d.eligible].sort_values('subject').reset_index(drop=True)
            z=at(df,6)
            counts.append(dict(arm=arm,roi=roi,n_total=df.subject.nunique(),n=len(z),nJ=z.J.count(),
                median_pairs=z.pairs.median(),median_neff=z.neff.median(),median_coverage=z.coverage.median(),
                median_purity=z.purity.median(),age=z.age.mean(),sd_age=z.age.std(),female=int(z.sex.str.upper().str.startswith('F').sum()),
                gap=z.gap_days.median(),suvr=z.mean_suvr.mean(),sd_suvr=z.mean_suvr.std()))
            for feature in FEATURES:
                fits={}
                for l in LAYERS:
                    a=at(df,l).dropna(subset=[feature])
                    r=at(ref,l).dropna(subset=[feature])
                    assert a.subject.is_unique and list(a.subject)==list(z.dropna(subset=[feature]).subject)
                    keys=dict(arm=arm,roi=roi,feature=feature,layer=l)
                    est,u=ols(a,feature,r)
                    fits[l]=(est['beta'],u)
                    raw.append(dict(**keys,**est))
                    for label,extra in [('global_volume',['G','volume_mm3','icv_mm3']),('conditional',dict(D=['H','J'],H=['D','J'],J=['D','H'])[feature])]:
                        b=a.dropna(subset=extra)
                        sub=r.dropna(subset=extra)
                        adjusted.append(dict(**keys,model=label,**ols(b,feature,sub,extra)[0]))
                for first,last in itertools.combinations(LAYERS,2):
                    x,v=fits[first];y,w=fits[last]
                    pair.append(dict(arm=arm,roi=roi,feature=feature,first=first,last=last,**inference(x-y,v-w,5)))
            # Local specificity relative to SF in the same subjects, matched units.
            if roi==MTC:
                for f in FEATURES:
                    def paired(d):
                        sub=d[(d.layer==6)&d.geom_ok&(d.roi==SFC)]
                        return at(d,6).merge(sub[KEY+[f]].rename(columns={f:'remote'}),on=KEY,validate='one_to_one').dropna(subset=[f,'remote'])
                    a,r=paired(df),paired(ref)
                    ma,u=ols(a,f,r,('remote',))
                    mb,v=ols(a,'remote',r,(f,))
                    specific.append(dict(arm=arm,feature=f,mt=ma['beta'],sf=mb['beta'],**inference(ma['beta']-mb['beta'],u-v,6)))
    root=c['output']/'summary'
    for label,rows,groups in [('grid',raw,['arm']),('conditional',adjusted,['arm','model']),('depth',pair,['arm']),('specificity',specific,['arm'])]:
        table=bhtab(rows,groups)
        if label in ('grid','depth'):
            ids=table.arm.isin(['FTP_train','AV45_separate','FBB_separate'])
            table.loc[ids,'q162']=multipletests(table.loc[ids,'p'],method='fdr_bh')[1]
        save(table,root/(label+'.csv'))
    save(pd.DataFrame(counts),root/'cohorts.csv')

def global_test(c,ftp,amy):
    def merge(d,ab):
        path=c['pet_dir']/(c['abeta_manifest'] if ab else c.get('tau_manifest','tau.xlsx'))
        endpoints=['Summary SUVR','Centiloids'] if ab else ['META_TEMPORAL_SUVR']
        g=pd.read_excel(path,usecols=['Subject','PET ID','T1 ID',*endpoints]).rename(columns={'Subject':'subject','PET ID':'pet_id','T1 ID':'t1_id'})
        s=d[(d.roi==MTC)&(d.layer==6)].merge(g,on=KEY,validate='one_to_one')
        assert len(s)==d.subject.nunique()
        for col in endpoints:s[col]=pd.to_numeric(s[col],errors='coerce')
        return s
    rows=[]
    for arm,s,r in cohorts(c,merge(ftp,False),merge(amy,True)):
        for col in (['META_TEMPORAL_SUVR'] if arm.startswith('FTP') else ['Centiloids','Summary SUVR']):
            a=s.dropna(subset=[col])
            estim,_=ols(a,'G',r.dropna(subset=[col]),outcome=col)
            rows.append(dict(arm=arm,endpoint=col,**estim))
    x=pd.DataFrame(rows)
    x['q10']=multipletests(x.p,method='fdr_bh')[1]
    save(x,c['output']/'summary/global.csv')

def longitudinal(c,d):
    rows=[]
    for roi in REGIONS:
        x=d[(d.layer==6)&(d.roi==roi)].copy()
        base=x[x.visit_order==1].set_index('subject')
        x['baseline_age']=x.subject.map(base.age)
        x['time_years']=(pd.to_datetime(x.pet_date)-pd.to_datetime(x.subject.map(base.pet_date))).dt.days/365.25
        for k in FEATURES:
            g=x[x.eligible].dropna(subset=[k]).copy()
            sd=base.loc[base.eligible&(base.split=='train'),k].std()
            g['between']=g.groupby('subject')[k].transform('mean')/sd
            g['within']=g[k]/sd-g.between
            rows.append(dict(roi=roi,feature=k,unit=sd,repeated=int((g.subject.value_counts()>1).sum()),
                **fit(g,'within',extra='between + time_years',group='subject',cov='baseline_age + C(sex) + gap_days')))
    table=pd.DataFrame(rows)
    table['q18']=multipletests(table.p.fillna(1),method='fdr_bh')[1]
    save(table,c['output']/'summary/longitudinal.csv')

if __name__=='__main__':
    import os
    c=selected()
    if "TAU_MANIFEST" in os.environ:c["tau_manifest"]=os.environ["TAU_MANIFEST"]
    def data(k):
        df=joined(c,k)
        return df[df.threshold==.1].copy()
    a,b=data('index'),data('abeta')
    grid(c,a,b)
    global_test(c,a,b)
    longitudinal(c,data('all'))
    print('FINISHED associations')
