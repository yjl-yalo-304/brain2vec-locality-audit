"""Post hoc checks on aggregate findings. Reuse the locked features and partitions."""
import numpy as np
import pandas as pd
from common import KEY,MTC,SFC,save,manifest
from adapt import selected
from associations import ols,bhtab

HC='HPC_hippocampus'

def pair(x,roi,k,l):
    x=x[(x.layer==l)&(x.threshold==.10)]
    a=x[(x.roi==roi)&x.eligible]
    s=x[(x.roi==SFC)&x.geom_ok]
    return a.merge(s[KEY+[k]].rename(columns={k:'remote'}),on=KEY,validate='one_to_one').dropna(
        subset=[k,'remote','G','volume_mm3','purity','icv_mm3'])

def follow(c):
    root=c['output']
    visits=pd.read_csv(root/'all/joined.csv')
    rows=[]
    for roi,k in [(MTC,'J'),(HC,'D')]:
        x=pair(visits,roi,k,6)
        x['date']=pd.to_datetime(x.pet_date)
        x=x.sort_values(['date','visit_order'])
        a=x.drop_duplicates('subject').set_index('subject')
        b=x.drop_duplicates('subject',keep='last').set_index('subject').loc[a.index]
        ok=b.date>a.date
        a,b=a.loc[ok],b.loc[ok]
        assert len(a)>30 and a.sex.eq(b.sex).all()
        years=(b.date-a.date).dt.days/365.25
        fields=['gap_days','mean_suvr',k,'G','volume_mm3','purity','remote']
        change=b[fields]-a[fields]
        change=change.assign(age=a.age,sex=a.sex,years=years)
        train=visits[(visits.roi==roi)&(visits.layer==6)&(visits.threshold==.10)&visits.eligible&
                     (visits.visit_order==1)&(visits.split=='train')]
        for label,extra in [('elapsed',['years']),('adjusted',['years','G','volume_mm3','purity','remote'])]:
            # Only the target change is scaled against the training cross-sectional SD.
            ref=change.copy()
            stats,_=ols(change,k,ref,extra)
            factor=train[k].std()/ref[k].std()
            for name in ('beta','low','high','se'):stats[name]*=factor
            stats.update(scale=train[k].std(),mean=change[k].mean())
            rows.append(dict(arm='FTP_change',roi=roi,layer=6,feature=k,model=label,
                        median_years=years.median(),n_training=int(a.split.eq('train').sum()),**stats))
    a=pair(pd.read_csv(root/'abeta/joined.csv'),HC,'D',3)
    g=pd.read_excel(c['pet_dir']/c['abeta_manifest'],usecols=['Subject','PET ID','T1 ID','Summary SUVR'])
    g=g.rename(columns={'Subject':'subject','T1 ID':'t1_id','PET ID':'pet_id','Summary SUVR':'summary'})
    d=a.merge(g,on=KEY,validate='one_to_one')
    assert len(d)==len(a)
    d['summary']=pd.to_numeric(d.summary,errors='coerce')
    d=d[~d.subject.isin(manifest(c,'all').subject)].dropna(subset=['summary'])
    for arm,x in d.groupby('tracer'):
        for label,extra in [('base',[]),('uptake',['summary']),
                            ('adjusted',['summary','G','volume_mm3','icv_mm3','purity','remote'])]:
            rows.append(dict(arm=arm,roi=HC,layer=3,feature='D',model=label,**ols(x,'D',x,extra)[0]))
    assert len(rows)==10
    save(bhtab([dict(family='posthoc',**r) for r in rows],['family']),root/'summary/followup.csv')
    print('FINISHED followup')

if __name__=='__main__':follow(selected())
