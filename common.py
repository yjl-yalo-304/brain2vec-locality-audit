import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MTC = 'MTC_middletemporal'
SFC = 'SFC_superiorfrontal'
REGIONS = {MTC:(1015,2015), 'ERC_entorhinal':(1006,2006),
           'HPC_hippocampus':(17,53),'PCC_isthmuscingulate':(1010,2010),
           'PRC_precuneus':(1025,2025), SFC:(1028,2028)}
LAYERS = (3,6,12)
KEY = ['subject','pet_id','t1_id']
BASE = Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as fp:
        for buf in iter(lambda:fp.read(1048576),b''):
            h.update(buf)
    return h.hexdigest()

def config(path=BASE/'config.json'):
    path=Path(path).resolve()
    c=json.loads(path.read_text(encoding='utf-8-sig'))
    for k in ('repo','data','output','pet_dir','tau_roi','abeta_roi','tau_seg','abeta_seg',
              'native_root','site_table','exclude'):
        if c[k]:
            c[k]=(path.parent/c[k]).resolve()
    c['template']=c['repo']/'registration/img_template.nii.gz'
    c['weights']=c['repo']/'weights/brain2vec.safetensors'
    return c

def verify(c):
    for k,label in [('weights','weight'),('template','template')]:
        if sha(c[k])!=c[label+'_sha256']:
            raise ValueError(f'Unexpected SHA256 for {c[k]}')
    for file in ['brain2vec','utils']:
        if not (c['repo']/f'Brain2Vec/models/{file}.py').is_file():
            raise FileNotFoundError('Check repo in config.json')

def save(df,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(path)

def write_json(obj,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def tau(c):
    t=pd.read_csv(c['data']/'tau_all_visits.csv')
    if t[KEY].isna().any().any() or t.pet_id.duplicated().any() or t.t1_id.duplicated().any():
        raise ValueError('Invalid Tau IDs')
    if (not t.tracer.eq('FTP').all() or not t.gap_days.between(0,30).all()
        or not t.split.isin(['train','val','test']).all() or t.groupby('subject').split.nunique().max()!=1
        or not t.visit_order.eq(1).groupby(t.subject).sum().eq(1).all()):
        raise ValueError('Invalid Tau visits, split or tracer')
    expect=(t.visit_order==1)&(t.diagnosis=='NC')&(t.split=='train')
    if not t.ref_candidate.eq(expect).all():
        raise ValueError('Reference candidates inconsistent')
    return t

def manifest(c,cohort):
    if cohort=='pilot':
        d=pd.read_csv(c['data']/'pilot30_T1_only.csv')
        if d.subject.duplicated().any() or d.t1_id.duplicated().any():
            raise ValueError('Duplicate pilot')
    elif cohort=='abeta':
        d=pd.read_excel(c['pet_dir']/c.get('abeta_manifest', 'amyloid.xlsx'),
                        usecols=['Subject','T1 ID','PET ID','T1 path','Sex','Age','Local tracer','PET-MRI时间差(天)'])
        d=d.rename(columns={'Subject':'subject','T1 ID':'t1_id','PET ID':'pet_id','T1 path':'t1_path',
                            'Sex':'sex','Age':'age','Local tracer':'tracer','PET-MRI时间差(天)':'gap_days'})
        if d.subject.duplicated().any() or d.t1_id.duplicated().any() or not d.tracer.isin(['FBB','AV45']).all():
            raise ValueError('Check Abeta unique manifest')
        d['split']='extension'
        d['visit_order']=1
        d['ref_candidate']=False
    else:
        d=tau(c)
        if cohort!='all':
            d=d[d.visit_order==1]
        if cohort in ('train','test','val'):
            d=d[d.split==cohort]
    if not d.t1_id.str.fullmatch(r'I\d+').fillna(False).all():
        raise ValueError('Bad T1 id')
    if c['exclude']:
        d=d[~d.t1_id.isin(pd.read_csv(c['exclude']).t1_id)]
    return d.reset_index(drop=True)

def inputs(c,r,cohort):
    if Path(r.t1_path).parent.name!=r.t1_id:
        raise ValueError('Manifest T1 ID mismatch')
    root=c['native_root']/r.t1_id if c['native_root'] else Path(r.t1_path).parent
    seg=c['abeta_seg' if cohort=='abeta' else 'tau_seg']/r.t1_id/'synthseg_native_1mm.nii.gz'
    return root/'T1_brain_native.nii.gz',seg

def folder(c,cohort,t1):
    return c['output']/('abeta' if cohort=='abeta' else 'tau')/'cache'/t1

def read_pet(c,ab=False):
    p=pd.read_csv(c['abeta_roi' if ab else 'tau_roi'])
    if 'pet_status' not in p and 'roi_status' in p:
        p=p.rename(columns={'roi_status':'pet_status'})
    if 'cohort' in p and not p.cohort.eq('Abeta' if ab else 'Tau').all():
        raise ValueError('Unexpected PET cohort')
    if p.duplicated(KEY+['roi']).any():
        raise ValueError('Non-unique PET keys')
    for roi,labels in REGIONS.items():
        s=p.loc[p.roi==roi]
        if s.empty or not (s.left_label.eq(labels[0])&s.right_label.eq(labels[1])).all():
            raise ValueError('Check ROI labels: '+roi)
    if not p.pet_coverage.dropna().between(0,1).all():
        raise ValueError('Invalid coverage')
    return p[p.roi.isin(REGIONS)]
