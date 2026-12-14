"""Pool adapted tokens with subject-invariant training masks. Save private arrays only."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from common import REGIONS, KEY, manifest, folder, save
from features import signature, geometry
from adapt import selected
from experiments import scan
from benchmark import glcm

def prepare(c,root):
    rows=manifest(c,'index')
    assert rows.subject.is_unique and rows.t1_id.is_unique
    def check(r):
        d=folder(c,'index',r.t1_id)
        m=json.loads((d/'meta.json').read_text())
        assert m['subject']==r.subject and m['t1_id']==r.t1_id and m['signature']==signature(c)
        return d/'tokens.npz'
    def occupancy(r):
        with np.load(check(r),allow_pickle=False) as src:
            return src['occ']
    with ThreadPoolExecutor(5) as pool:
        template=np.mean(list(pool.map(occupancy,rows[rows.split=='train'].itertuples())),axis=0)
    weights=[]
    for occ in template:
        mask,w,g=geometry(occ)
        assert g['bilateral'] and len(w)>=3
        v=np.zeros(4096);v[mask]=w
        weights.append(v)
    weights=np.array(weights+[np.full(4096,1/4096)],dtype=np.float32)
    def pool_one(r):
        with np.load(check(r),allow_pickle=False) as src:
            t=src['tokens'].astype(np.float32)
        assert t.shape==(3,4096,768)
        np.testing.assert_allclose(np.linalg.norm(t,axis=-1),1,atol=1.e-4)
        return weights@t
    vectors=[]
    with ThreadPoolExecutor(5) as pool:
        for i,v in enumerate(pool.map(pool_one,rows.itertuples()),1):
            vectors.append(v)
            if i%50==0:print(i,'pooled',flush=True)
    np.savez(root/'pooled.npz',ids=rows.t1_id.to_numpy(dtype=str),vectors=np.stack(vectors),weights=weights)
    print('FINISHED pooling',len(rows),np.count_nonzero(weights,axis=1),flush=True)

def tissue(x,s,labels):
    # A three-voxel margin exactly covers the three dilation iterations.
    m=np.isin(s,labels)
    ix=np.where(m)
    box=tuple(slice(max(0,a.min()-3),a.max()+4) for a in ix)
    x,s,m=x[box],s[box],m[box]
    edge=binary_dilation(m,iterations=3)&~m
    wm=edge&np.isin(s,[2,41])
    fluid=edge&np.isin(s,[4,5,14,15,24,43,44])
    return dict(wm_gap=x[wm].mean()-x[m].mean() if wm.sum()>10 else np.nan,
                csf=fluid.sum()/max(1,edge.sum()),**glcm(x,m))

def measure(c,root):
    # Check the cropped calculation against the original full-volume measurements.
    old=pd.read_csv(c['output']/'index/challenge_private.csv')
    old=old[old.layer==6].set_index(['t1_id','roi'])
    for t in manifest(c,'train').head(4).t1_id:
        x,s,_=scan(folder(c,'index',t))
        for roi,labels in REGIONS.items():
            vals=tissue(x,s,labels)
            np.testing.assert_allclose(list(vals.values()),old.loc[(t,roi),list(vals)].to_numpy(float),atol=1.e-5)
    amy=manifest(c,'abeta')
    unique=amy[~amy.subject.isin(manifest(c,'all').subject)]
    def describe(t):
        x,s,_=scan(folder(c,'abeta',t))
        return [dict(t1_id=t,roi=roi,**tissue(x,s,labels)) for roi,labels in REGIONS.items()]
    results=[]
    with ThreadPoolExecutor(6) as pool:
        for i,items in enumerate(pool.map(describe,unique.t1_id),1):
            results.extend(items)
            if i%100==0:print(i,'measured',flush=True)
    save(pd.DataFrame(results),root/'amy_measurements.csv')
    print('FINISHED measurements',len(unique))

if __name__=='__main__':
    c=selected()
    root=c['output']/'layers'
    root.mkdir(exist_ok=True)
    if not (root/'pooled.npz').exists():prepare(c,root)
    if not (root/'amy_measurements.csv').exists():measure(c,root)
