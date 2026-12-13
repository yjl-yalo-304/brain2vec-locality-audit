"""Check global anatomical axis order of the supplied T1-to-PET-grid affines.

This does not assess alignment of PET signal within the template grid.
"""
import os,sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.getcwd())
import numpy as np
import pandas as pd
from imaging import image,fslaff
from common import config,manifest,inputs,save

def rotation(native,template,mat):
    return (template.affine@np.linalg.inv(fslaff(template))@mat@fslaff(native)@np.linalg.inv(native.affine))[:3,:3]

def audit(c,cohort):
    def check(r):
        brain,_=inputs(c,r,cohort)
        ref=brain.with_name('T1_brain_MNI_1mm.nii.gz')
        f=brain.with_name('T1_to_MNI_affine.mat')
        if not (ref.exists() and f.exists()):
            return dict(t1_id=r.t1_id,status='unavailable')
        arr=rotation(image(brain),image(ref),np.loadtxt(f))
        a=np.diag(arr)/np.linalg.norm(arr,axis=0)
        status='ok' if (np.linalg.det(arr)>0 and np.all(a>0)) else 'flag'
        return dict(t1_id=r.t1_id,status=status,min_cos=a.min())
    with ThreadPoolExecutor(6) as pool:
        records=pd.DataFrame(pool.map(check,manifest(c,cohort).itertuples()))
    save(records,c['output']/cohort/'transform_review_private.csv')
    counts=records.status.value_counts()
    return dict(cohort=cohort,total=len(records),ok=counts.get('ok',0),flags=counts.get('flag',0),
                missing=counts.get('unavailable',0),min_cos=records.get('min_cos',pd.Series(dtype=float)).min())

if __name__=='__main__':
    c=config()
    summary=pd.DataFrame([audit(c,k) for k in ('all','abeta')])
    save(summary,c['output']/'transform_summary.csv')
    print(summary.to_string(index=False))
