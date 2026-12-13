"""Parallel, bounded affine preparation with serial GPU inference.

Run from the directory containing config.json. The original registration,
encoder and feature definitions remain the authority for the cache format.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from tempfile import TemporaryDirectory
from pathlib import Path
sys.path.insert(0,os.getcwd())
import numpy as np
import pandas as pd
import nibabel as nib
import torchio
import torch
from common import config, manifest, save, write_json, folder, REGIONS, inputs, sha
from encoder import load,extract
from features import geometry,signature,cached
from imaging import register,save_case,fingerprint
from run import paths

def bounded(pool, fn, items, capacity):
    jobs={}
    it=iter(items)
    while True:
        while len(jobs)<capacity:
            arg=next(it,None)
            if arg is None:
                break
            jobs[pool.submit(fn,arg)]=arg
        if not jobs:
            return
        done,_=wait(jobs,return_when=FIRST_COMPLETED)
        for future in done:
            yield jobs.pop(future),future

def check_equivalence(c,model,pool):
    def compare(r):
        with TemporaryDirectory(dir=c['output']/'pilot') as work:
            x,s,aff,v,i=register(c,r,'pilot',Path(work))
            d=folder(c,'pilot',r.t1_id)
            old=nib.load(d/'t1.nii.gz')
            mask=nib.load(d/'seg.nii.gz')
            return x,float(abs(x[0].numpy()-old.get_fdata()).max()),float((s!=np.asarray(mask.dataobj)).mean()),float(abs(aff-old.affine).max())
    rows=[]
    for r,job in bounded(pool,compare,manifest(c,'pilot').head(2).itertuples(),2):
        x,dx,ds,da=job.result()
        cls,t=extract(model,x,c['seed'])
        saved,g=cached(c,'pilot',r)
        sim=(t.numpy()*saved).sum(-1)
        rows.append(dict(max_image_diff=dx,label_disagreement=ds,affine_diff=da,
                         mean_token_cos=float(sim.mean()),min_token_cos=float(sim.min()),
                         cls_cos=float(g@cls.numpy()/cls.norm().item())))
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    save(df,c['output']/'pilot'/'equivalence.csv')
    # Different CPU microarchitectures can affect nonlinear optimization.
    if not ((df.label_disagreement<.002)&(df.affine_diff<.001)&(df.mean_token_cos>.999)&(df.cls_cos>.999)).all():
        raise RuntimeError('Review differences in repeated FLIRT or inference')

def run(c,model,pool,k,n):
    data=manifest(c,k)
    out=c['output']/k
    paths(c,k,data,'')
    expected=signature(c)
    def prepare(r):
        d=folder(c,k,r.t1_id)
        d.mkdir(parents=True,exist_ok=True)
        meta=d/'meta.json'
        fp=fingerprint(c,r,k)
        if meta.exists():
            info=json.loads(meta.read_text(encoding='utf8'))
            if (info['subject']!=r.subject or info['signature']!=expected or
                info['sources']!=fp or info['t1_id']!=r.t1_id):
                raise ValueError('Stale cache')
            return d,fp,None
        return d,fp,register(c,r,k,d)
    errors=[]
    rows=[]
    start=time.monotonic()
    for i,(r,job) in enumerate(bounded(pool,prepare,data.itertuples(),n+2),1):
        try:
            d,fp,result=job.result()
            if result is not None:
                info=save_case(c,r,model,d,result)
                tmp=d/'meta.pending'
                write_json(dict(**info,sources=fp),tmp)
                tmp.replace(d/'meta.json')
            with np.load(d/'tokens.npz') as z:
                occ=z['occ']
            for j,roi in enumerate(REGIONS):
                rows.append(dict(subject=r.subject,t1_id=r.t1_id,roi=roi,**geometry(occ[j])[2]))
        except Exception as exc:
            print('ERROR',type(exc).__name__,flush=True)
            errors.append(dict(t1_id=r.t1_id,error=repr(exc)))
            save(pd.DataFrame(errors),out/'errors.csv')
            if len(errors)>=5:
                raise RuntimeError('Five failures. Stop to inspect errors.csv') from exc
        if i%10==0 or i==len(data):
            print(f'{i}/{len(data)} {k} seconds={time.monotonic()-start:.1f} errors={len(errors)}',flush=True)
    save(pd.DataFrame(rows),out/'geometry.csv')
    save(pd.DataFrame(errors,columns=['t1_id','error']),out/'errors.csv')
    if errors:
        raise RuntimeError('Resolve all failed scans before scoring')
    print(pd.DataFrame(rows).groupby('roi').geom_ok.agg(['sum','count']))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cohorts',nargs='+',choices=['pilot','index','all','abeta','train','equivalence'])
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    c=config()
    model=load(c)
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for k in a.cohorts:
            if k=='equivalence':
                check_equivalence(c,model,pool)
            elif k=='pilot':
                run(c,model,pool,k,a.workers)
            else:
                if json.loads((c['output']/'pilot'/'gate.json').read_text())['go'] is not True:
                    raise RuntimeError('Pilot must pass first')
                run(c,model,pool,k,a.workers)

if __name__=='__main__':
    main()
