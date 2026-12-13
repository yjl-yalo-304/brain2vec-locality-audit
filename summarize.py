"""Aggregate summaries. Keep inputs, individual files and raw logs private."""
import os,sys
sys.path.insert(0,os.getcwd())
import numpy as np
import pandas as pd
from common import config,save,manifest,MTC,SFC,REGIONS
from analysis import scale,fit

def summaries(c,k):
    out=c['output']/k
    d=pd.read_csv(out/'joined.csv')
    a=d[(d.layer==6)&(d.threshold==.1)]
    rows=[]
    for (roi,split,tracer),g in a.groupby(['roi','split','tracer']):
        e=g[g.eligible]
        rows.append(dict(roi=roi,split=split,tracer=tracer,total=len(g),geometry=int(g.geom_ok.sum()),
            pet=int((g.pet_status.isin(['ok','partial_pet_coverage'])&g.pet_coverage.ge(.95)&np.isfinite(g.mean_suvr)).sum()),
            kept=len(e),n=e.subject.nunique(),neff=g.neff.median(),coverage=g.coverage.median(),purity=g.purity.median()))
    save(pd.DataFrame(rows),out/'flow.csv')
    a=a[(a.roi==MTC)&a.eligible]
    rows=[]
    for (split,tracer),g in a.groupby(['split','tracer']):
        rows.append(dict(split=split,tracer=tracer,n=len(g),subjects=g.subject.nunique(),
            age=g.age.mean(),age_sd=g.age.std(),female=int(g.sex.astype(str).str.upper().str.startswith('F').sum()),
            gap=g.gap_days.median(),gap_max=g.gap_days.max(),suvr=g.mean_suvr.mean(),sd=g.mean_suvr.std(),
            nc=int(g.diagnosis.eq('NC').sum()) if 'diagnosis' in g else None,
            mci=int(g.diagnosis.eq('MCI').sum()) if 'diagnosis' in g else None,
            ad=int(g.diagnosis.eq('AD').sum()) if 'diagnosis' in g else None,
            dmean=g.D.mean(),dsd=g.D.std(),ref_min=g.ref_n.min(),ref_max=g.ref_n.max()))
    save(pd.DataFrame(rows),out/'description.csv')
    if k=='all':
        save(pd.DataFrame([dict(n=len(a),subjects=a.subject.nunique(),repeated=int((a.subject.value_counts()>1).sum()),
             followup=a.groupby('subject').time_years.max().loc[lambda x:x>0].median())]),out/'repeat.csv')
    if k=='index':
        tr=a[a.split=='train']
        te=scale(tr,a[a.split=='test'],'D')
        import statsmodels.formula.api as sm
        f=sm.ols('mean_suvr ~ z + age + C(sex) + gap_days',te,missing='raise').fit()
        v=sm.ols('z ~ age + C(sex) + gap_days',te,missing='raise').fit().resid
        u=sm.ols('mean_suvr ~ age + C(sex) + gap_days',te,missing='raise').fit().resid
        b=np.array([
           np.linalg.lstsq(np.delete(f.model.exog,i,0),np.delete(f.model.endog,i),rcond=None)[0][f.model.exog_names.index('z')] for i in range(len(te))])
        save(pd.DataFrame([dict(n=len(te),partial=np.corrcoef(v,u)[0,1],loo_min=b.min(),loo_max=b.max(),
            max_cook=f.get_influence().cooks_distance[0].max(),raw=te.z.corr(te.mean_suvr))]),out/'diagnostics.csv')

def latent(c):
    root=c['output']/'latent'
    frames=[]
    for roi in (MTC,SFC):
        d=pd.read_csv(root/roi/'recon_qc.csv')
        q=d.groupby(['kind','alpha']).agg(n=('t1_id','size'),mae=('mae_original','mean'),
            change=('change_from_zero','mean'),contrast=('gray_white','mean')).reset_index()
        q['roi']=roi
        q['matched_pairs']=len(pd.read_csv(root/'pairs.csv'))
        frames.append(q)
    save(pd.concat(frames),root/'summary.csv')
if __name__=='__main__':
    c=config()
    for k in sys.argv[1:]:
        if k=='latent':
            latent(c)
        else:
            summaries(c,k)
