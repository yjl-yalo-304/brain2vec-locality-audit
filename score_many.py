"""Bounded, ordered equivalent of features.score, with optional subset reuse."""
import argparse,sys,os
sys.path.insert(0,os.getcwd())
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import config,manifest,save,write_json,LAYERS,REGIONS
from features import reference,signature,cached,distances,metrics,unit

def score_many(c,cohort,workers=4):
    ref,g,subjects=reference(c)
    norm=unit(ref)
    gn=unit(g)
    root=c['output']/cohort
    data=manifest(c,cohort)
    write_json(dict(status='incomplete'),root/'features.json')
    target=root/'maps'
    target.mkdir(exist_ok=True)
    def process(r):
        v,cls,occ,vol,icv=cached(c,cohort,r,True)
        other=subjects.get(r.subject)
        if other is not None:
            own=(v,cls) if other.t1_id==r.t1_id and cohort!='abeta' else cached(c,'train',other)
            d,G=distances(v,cls,ref,g,own)
        else:
            d=1-np.einsum('lpc,lpc->lp',v,norm).clip(-1,1)
            G=1-np.clip(cls@gn,-1,1)
        if r.Index<3:
            a,b=distances(v,cls,ref,g,own if other is not None else None)
            np.testing.assert_allclose(a,d,atol=1e-10)
            np.testing.assert_allclose(b,G,atol=1e-10)
        np.save(target/(r.t1_id+'.npy'),d.reshape(3,16,16,16).astype('float32'))
        return [dict(subject=r.subject,t1_id=r.t1_id,pet_id=r.pet_id,roi=roi,layer=layer,
                     threshold=q,G=G,ref_n=len(subjects)-int(other is not None),volume_mm3=vol[j],
                     icv_mm3=icv,**metrics(occ[j],d[i],q))
                for j,roi in enumerate(REGIONS) for i,layer in enumerate(LAYERS) for q in (.05,.1,.2)]
    rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,z in enumerate(pool.map(process,data.itertuples()),1):
            rows.extend(z)
            if i%50==0 or i==len(data):
                print(f'{i}/{len(data)} scored {cohort}',flush=True)
    table=pd.DataFrame(rows)
    for k in ([cohort,'train'] if cohort=='index' else [cohort]):
        out=c['output']/k
        subset=data if k==cohort else manifest(c,k)
        selected=table[table.t1_id.isin(subset.t1_id)]
        assert len(selected)==len(subset)*54
        save(selected,out/'features.csv')
        if k!=cohort:
            from shutil import copyfile
            (out/'maps').mkdir(exist_ok=True)
            for t in subset.t1_id:
                copyfile(target/(t+'.npy'),out/'maps'/(t+'.npy'))
        write_json(dict(reference={s:r.t1_id for s,r in subjects.items()},signature=signature(c),
                        manifest=subset.t1_id.tolist()),out/'features.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cohort',choices=['index','all','abeta'])
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    score_many(config(),a.cohort,a.workers)
