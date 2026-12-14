"""Join only after T1 extraction. Association models are observational."""
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from common import MTC,SFC,KEY,REGIONS,LAYERS,manifest,read_pet,save
from features import signature

COV='age + C(sex) + gap_days'
GLCM=['entropy','contrast','autocorrelation','cluster_shade']

def feature_table(c,cohort):
    root=c['output']/cohort
    meta=json.loads((root/'features.json').read_text(encoding='utf-8'))
    m=manifest(c,cohort)
    ref=manifest(c,'train').query('ref_candidate == True')
    if (meta['signature']!=signature(c) or meta['manifest']!=list(m.t1_id)
        or meta['reference']!=dict(zip(ref.subject,ref.t1_id))):
        raise ValueError('Features stale. Re-run score')
    f=pd.read_csv(root/'features.csv')
    if f.duplicated(KEY+['roi','layer','threshold']).any() or len(f)!=len(m)*54:
        raise ValueError('Invalid number of feature rows')
    return m,f

def joined(c,cohort):
    m,f=feature_table(c,cohort)
    root=c['output']/cohort
    p=read_pet(c,cohort=='abeta')
    cols=KEY+['roi','mean_suvr','pet_coverage','pet_status','tracer']+[k for k in GLCM if k in p]
    d=f.merge(m.drop(columns=['t1_path']),on=KEY,how='left',validate='many_to_one')
    d=d.merge(p[cols],on=KEY+['roi','tracer'],how='left',validate='many_to_one',indicator=True)
    if (d._merge!='both').any():
        raise ValueError('Missing or mismatched subject/PET/T1/ROI/tracer keys')
    if c['site_table']:
        site=pd.read_csv(c['site_table'],dtype={'site':str})
        d=d.merge(site[['t1_id','site']],how='left',on='t1_id',validate='many_to_one')
        if d.site.isna().any():
            raise ValueError('Incomplete site table')
    d['eligible']=d.geom_ok & d.pet_status.isin(['ok','partial_pet_coverage']) & d.pet_coverage.ge(.95) & np.isfinite(d.mean_suvr)
    d['time_years']=(pd.to_datetime(d.pet_date)-pd.to_datetime(d.pet_date).groupby(d.subject).transform('min')).dt.days/365.25 if 'pet_date' in d else 0.
    save(d,root/'joined.csv')
    return d

def fit(d,term='z',extra='',group=None,outcome='mean_suvr',cov=COV):
    result=dict(n=len(d),subjects=d.subject.nunique(),method='HC3' if not group else 'random intercept '+group)
    try:
        if len(d)<15 or d[term].std()<1e-12:
            raise ValueError('Insufficient observations or variation')
        form=f'{outcome} ~ {term} + {cov}'+(' + '+extra if extra else '')
        with warnings.catch_warnings(record=True) as notes:
            if group:
                if d[group].nunique()<2:
                    raise ValueError('Only one grouping level')
                res=smf.mixedlm(form,d,groups=d[group],missing='raise').fit(method='powell',reml=True,disp=False)
                if not res.converged:
                    raise ValueError('Mixed model did not converge')
            else:
                res=smf.ols(form,d,missing='raise').fit(cov_type='HC3',use_t=True)
            x=res.model.exog
            if np.linalg.matrix_rank(x)!=x.shape[1]:
                raise ValueError('Rank deficient design')
            lo,hi=res.conf_int().loc[term]
            if not np.isfinite([lo,hi,res.pvalues[term]]).all():
                raise ValueError('Invalid model uncertainty')
            result.update(beta=res.params[term],low=lo,high=hi,p=res.pvalues[term],
                          status='ok',warnings=' | '.join(str(w.message) for w in notes))
    except Exception as e:
        result.update(status=str(e),p=np.nan)
    return result
