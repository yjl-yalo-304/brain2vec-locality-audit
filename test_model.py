"""Integration test with actual local weights, CBICA template and artificial labels."""
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import os
from shutil import copyfile

from common import config,write_json,MTC
from encoder import load
from imaging import image,save_case,resize,transform_labels
from features import cached,metrics
from experiments import change_masks,perturb
from features import score
import pandas as pd
import numpy as np
import torch
import nibabel as nib

def main():
    c=config()
    m=load(c)
    from Brain2Vec.dataloader.loader import NiftiLoader
    t=c['template']
    ref=image(t)
    fake=np.zeros(ref.shape,np.int16)
    fake[50:150,45:185,55:135]=2
    fake[55:80,75:125,65:88]=1015
    fake[120:145,75:125,65:88]=2015
    fake[60:85,52:78,95:120]=1028
    f=nib.Nifti1Image(fake,ref.affine)
    mapped=transform_labels(ref,f,ref,np.eye(4))
    np.testing.assert_array_equal(fake,mapped)
    x,s,a=resize(t,mapped)
    change_masks(s)
    official=NiftiLoader(mode='inference',in_dir=str(t.parent))
    other,_=official[official.mrids.index(t.name)]
    torch.testing.assert_close(x,other)
    with TemporaryDirectory() as tmp:
        c['output']=Path(tmp)
        r=SimpleNamespace(subject='synthetic',t1_id='I42')
        d=Path(tmp)/'tau/cache/I42'
        d.mkdir(parents=True)
        meta=save_case(c,r,m,d,(x,s,a,np.ones(6),1.))
        write_json(meta,d/'meta.json')
        vec,cls,occ,_,_=cached(c,'pilot',r,True)
        assert metrics(occ[0],np.ones(4096))['geom_ok']
        assert vec.shape==(3,4096,768) and cls.shape==(768,)
        # Three artificial identities sharing a template test the cache, not any biological signal.
        c['data']=Path(tmp)
        sample=[]
        for num in (42,43,44):
            t='I'+str(num)
            sub='synthetic' if num==42 else 'synthetic'+str(num)
            td=d.parent/t
            if td!=d:
                td.mkdir()
                write_json(dict(meta,subject=sub,t1_id=t),td/'meta.json')
                copyfile(d/'tokens.npz',td/'tokens.npz')
            sample.append(dict(subject=sub,t1_id=t,pet_id='I9'+str(num),visit_order=1,
                t1_path='example',tracer='FTP',gap_days=0,diagnosis='NC',split='train',ref_candidate=True))
        pd.DataFrame(sample).to_csv(Path(tmp)/'tau_all_visits.csv',index=False)
        score(c,'train')
        table=pd.read_csv(Path(tmp)/'train/features.csv')
        assert len(table)==162 and table.ref_n.eq(2).all()
        assert table.loc[table.roi==MTC,'D'].max()<1e-5
        if os.getenv('B2V_FULL_TEST')=='1':
            perturb(c,m,pd.DataFrame([vars(r)]))
            df=pd.read_csv(Path(tmp)/'pilot/perturbations.csv')
            assert len(df)==27 and np.isfinite(df.target_response).all()
        print('PASS: template geometry, official loader agreement, real weights, synthetic labels and cache',meta['patch_mm'])

if __name__=='__main__':
    main()
