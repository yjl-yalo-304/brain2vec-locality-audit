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

def scale(train,d,key):
    sd=train[key].std()
    if not np.isfinite(sd) or sd<1e-12:
        return d.assign(z=np.nan)
    return d.assign(z=(d[key]-train[key].mean())/sd)

def exploration(d):
    rows=[]
    for roi in REGIONS:
        for layer in LAYERS:
            x=d[(d.roi==roi)&(d.layer==layer)&(d.split=='train')&d.eligible&(d.threshold==.1)]
            for feature in ('D','H'):
                z=scale(x,x,feature).dropna(subset=['z'])
                rows.append(dict(roi=roi,layer=layer,feature=feature,
                                 **fit(z,group='site' if 'site' in z else None)))
    r=pd.DataFrame(rows)
    r['p_fdr']=multipletests(r.p.fillna(1),method='fdr_bh')[1]
    r.loc[r.p.isna(),'p_fdr']=np.nan
    return r

def comparison(d):
    required=['volume_mm3','icv_mm3',*GLCM,'z']
    if not set(required)<=set(d):
        return pd.DataFrame([dict(status='Missing GLCM or volume columns')])
    d=d.dropna(subset=required).copy()
    tr=d[d.split=='train']
    te=d[d.split=='test']
    if min(len(tr),len(te))<20:
        return pd.DataFrame([dict(status='Insufficient complete data including native ICV')])
    rows=[]
    previous=None
    for i,cols in enumerate([[],required[:2],required[:-1],required]):
        form='mean_suvr ~ '+COV+''.join(' + '+k for k in cols)
        result=smf.ols(form,tr,missing='raise').fit()
        y=te.mean_suvr
        denom=((y-y.mean())**2).sum()
        r2=1-((y-result.predict(te))**2).sum()/denom if denom>0 else np.nan
        rows.append(dict(model=i+1,formula=form,n_train=len(tr),n_test=len(te),test_R2=r2,
                         delta_R2=r2-previous if previous is not None else np.nan))
        previous=r2
    return pd.DataFrame(rows)

def specificity(x,other,seed):
    # Use each region's own training SD. Same test subjects and outcome in the joint model.
    other=scale(other[other.split=='train'],other,'D')
    t=x[x.split=='test'].merge(other[KEY+['z']].rename(columns={'z':'remote'}),on=KEY,validate='one_to_one')
    t=t.dropna(subset=['z','remote'])
    if len(t)<20:
        return dict(n=len(t),status='Insufficient matched data')
    fit0=smf.ols('mean_suvr ~ z + remote + '+COV,t).fit()
    ax=fit0.model.exog
    y=fit0.model.endog
    if np.linalg.matrix_rank(ax)<ax.shape[1]:
        return dict(n=len(t),status='Rank deficient')
    rng=np.random.default_rng(seed)
    a,b=[fit0.model.exog_names.index(k) for k in ('z','remote')]
    boot=[]
    for _ in range(2000):
        idx=rng.integers(len(t),size=len(t))
        if np.linalg.matrix_rank(ax[idx])==ax.shape[1]:
            coef=np.linalg.lstsq(ax[idx],y[idx],rcond=None)[0]
            boot.append(coef[a]-coef[b])
    if not boot:
        return dict(n=len(t),status='Bootstrap failed')
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(n=len(t),delta_beta=fit0.params.z-fit0.params.remote,low=lo,high=hi,n_boot=len(boot),status='ok')

def analyze(c,cohort):
    d=joined(c,cohort)
    out=c['output']/cohort
    region=d[(d.layer==6)&(d.roi==MTC)&d.eligible].copy()
    x=region[region.threshold==.1].copy()
    group='site' if 'site' in x else None
    if cohort=='train':
        save(exploration(d),out/'exploratory36.csv')
        return
    if cohort=='all':
        # Only the first actual visit supplies baseline age, even when that visit failed regional QC.
        base=d[(d.layer==6)&(d.roi==MTC)&(d.threshold==.1)&(d.visit_order==1)].set_index('subject')
        x['baseline_age']=x.subject.map(base.age)
        x['time_years']=(pd.to_datetime(x.pet_date)-pd.to_datetime(x.subject.map(base.pet_date))).dt.days/365.25
        x['between']=x.groupby('subject').D.transform('mean')
        x['within']=x.D-x.between
        save(pd.DataFrame([fit(x,'within',extra='between + time_years',group='subject',
                               cov='baseline_age + C(sex) + gap_days')]),out/'longitudinal.csv')
        return
    if cohort=='abeta':
        overlap=set(manifest(c,'all').subject)
        rows=[]
        for tracer,t in x.groupby('tracer'):
            for label,sub in [('all',t),('nonoverlap',t[~t.subject.isin(overlap)])]:
                rows.append(dict(tracer=tracer,subset=label,**fit(scale(t,sub,'D'),group=group)))
        save(pd.DataFrame(rows),out/'abeta.csv')
        return
    if cohort!='index':
        raise ValueError('Use train, index, abeta or all')
    x=scale(x[x.split=='train'],x,'D')
    te=x[x.split=='test'].dropna(subset=['z'])
    rows=[]
    for label,sub,cov in [('primary',te,''),('full_pet',te[te.pet_coverage==1],''),
                          ('global',te,'G'),('diagnosis',te,'C(diagnosis)'),
                          ('volume',te.dropna(subset=['icv_mm3']),'volume_mm3 + icv_mm3')]:
        rows.append(dict(model=label,**fit(sub,extra=cov,group=group)))
    if set(GLCM)<=set(te):
        rows.append(dict(model='volume_GLCM',**fit(te.dropna(subset=['icv_mm3',*GLCM]),
                            extra='volume_mm3 + icv_mm3 + '+' + '.join(GLCM),group=group)))
    for q in (.05,.20):
        t=region[region.threshold==q]
        rows.append(dict(model=f'occupancy_{q}',**fit(scale(t[t.split=='train'],t[t.split=='test'],'D'),group=group)))
    save(pd.DataFrame(rows),out/'primary.csv')
    save(comparison(x),out/'nested_models.csv')
    remote=d[(d.roi==SFC)&(d.layer==6)&d.geom_ok&(d.threshold==.1)]
    save(pd.DataFrame([specificity(x,remote,c['seed'])]),out/'specificity.csv')
    save(exploration(d),out/'exploratory36.csv')
    if rows[0]['status']!='ok':
        raise RuntimeError('Primary model: '+rows[0]['status'])
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4))
    ax.scatter(te.z,te.mean_suvr,alpha=.65,color='#087f8c')
    ax.set(xlabel='Middle temporal D (training SD)',ylabel='FTP SUVR',title='Held-out subjects | unadjusted')
    fig.tight_layout()
    fig.savefig(out/'test_scatter.png',dpi=180)
    plt.close(fig)

def global_analysis(c,cohort):
    if cohort not in ['abeta','train','index']:
        raise ValueError('Global models require train, index or abeta')
    ab=cohort=='abeta'
    out=c['output']/cohort
    m,f=feature_table(c,cohort)
    path=c['pet_dir']/(c.get('abeta_manifest', 'amyloid.xlsx') if ab else 'tau.xlsx')
    metric='Centiloids' if ab else 'META_TEMPORAL_SUVR'
    y=pd.read_excel(path,usecols=['Subject','T1 ID','PET ID',metric]).rename(
        columns={'Subject':'subject','PET ID':'pet_id','T1 ID':'t1_id',metric:'outcome'})
    t=m.merge(f[KEY+['G']].drop_duplicates(),on=KEY,validate='one_to_one').merge(y,on=KEY,validate='one_to_one')
    if len(t)!=len(m):
        raise ValueError('Global key mismatch')
    rows=[]
    for tracer,s in t.dropna(subset=['outcome']).groupby('tracer'):
        a=s if ab else s[s.split=='train']
        b=s[s.split=='test'] if cohort=='index' else s
        rows.append(dict(tracer=tracer,outcome=metric,**fit(scale(a,b,'G'),outcome='outcome')))
    save(pd.DataFrame(rows),out/'global.csv')
