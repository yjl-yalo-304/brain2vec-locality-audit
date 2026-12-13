"""Outcome-blind geometry, orientation, registration and numerical gate."""
import os, sys
sys.path.insert(0,os.getcwd())
import numpy as np
import pandas as pd
import nibabel as nib
import torchio as tio
from common import MTC,REGIONS,manifest,folder,config,save,write_json
from scipy.ndimage import center_of_mass

def checks(c):
    root=c['output']/'pilot'
    geom=pd.read_csv(root/'geometry.csv')
    passed=geom[(geom.roi==MTC)&geom.geom_ok]
    template=tio.Resize((128,)*3)(tio.ScalarImage(c['template']))
    t=template.data[0].numpy().astype(float)
    rows=[]
    for r in manifest(c,'pilot').itertuples():
        d=folder(c,'pilot',r.t1_id)
        x=nib.load(d/'t1.nii.gz')
        seg=nib.load(d/'seg.nii.gz')
        assert np.allclose(x.affine,seg.affine,atol=.001)
        assert np.allclose(x.affine,template.affine,atol=.001)
        s=np.asarray(seg.dataobj)
        v=x.get_fdata()
        a,b=REGIONS[MTC]
        left,right=[nib.affines.apply_affine(x.affine,center_of_mass(s==k))[0] for k in (a,b)]
        mid=nib.affines.apply_affine(x.affine,[63.5]*3)[0]
        corr=np.corrcoef(t.ravel(),v.ravel())[0,1]
        # Background in the skull-stripped image is constant after normalization.
        fg=v>np.median(v[0])+.001
        overlap=fg[s>0].mean()
        rows.append(dict(t1_id=r.t1_id,ncc=corr,lr_ok=bool(left<mid<right),overlap=overlap))
    qc=pd.DataFrame(rows)
    save(qc,root/'alignment.csv')
    p=pd.read_csv(root/'perturbations.csv')
    rep=p[p.experiment=='repeat']
    assert len(p)==30*27 and len(rep)==90 and p.t1_id.nunique()==30
    max_repeat=rep[['target_response','remote_response']].max().max()
    results=dict(n=len(qc),mtc_pass=len(passed),lr_pass=int(qc.lr_ok.sum()),
        ncc_min=qc.ncc.min(),ncc_median=qc.ncc.median(),overlap_min=qc.overlap.min(),
        max_repeat=max_repeat,patch_mm=(8*nib.affines.voxel_sizes(x.affine)).tolist())
    ok=(len(qc)==30 and len(passed)>=24 and qc.lr_ok.all() and qc.ncc.min()>.5
        and qc.overlap.min()>.85 and max_repeat<1.e-6 and np.isfinite(p[['target_response','remote_response']]).all().all())
    results['go']=bool(ok)
    print(results)
    write_json(results,root/'gate.json')
    if not ok:
        raise RuntimeError('Pilot gate failed. Review before continuing.')
if __name__=='__main__':
    checks(config())
